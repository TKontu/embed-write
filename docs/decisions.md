# Decisions

Append-only record of operator rulings and architecture decisions.

## D-001 — Executor lanes run on Codex (2026-11-23, operator)

- **Ruling:** supervised rounds run executor lanes on Codex whenever possible. Planning,
  independent review and merge decisions stay in Claude. A lane falls back to Claude only when
  Codex cannot run, with the reason recorded in that round's HANDOFF.md.
- **Launch:** `codex exec --approve-for-me -C <lane worktree> "<task>"` in the lane's Herdr tab.
- **Why this form:** this host does not allow unprivileged user namespaces, so Codex's
  `-s workspace-write` sandbox (bwrap) fails every shell command with
  `bwrap: No permissions to create a new namespace`. `--approve-for-me` routes each approval to
  Codex's automatic reviewer, which can approve running outside the sandbox; it is the mode the
  iknosreview loop uses. `--full-auto` no longer exists in codex 0.166. Verified 2026-11-23 with a
  probe that writes a file: `-s workspace-write` failed, `--approve-for-me` succeeded.
- **Carried in:** the round prompt in `scripts/round_supervisor.py`.

## D-002 — Standing merge delegation to the planner (2026-11-23, operator)

- **Ruling:** the loop must not wait on the operator for routine merges. The round planner merges
  any PR whose current head passed independent review (`/review-round`), passed the configured
  gate, and is mergeable, following `/merge-round`.
- **Still the operator's:** PRs that change `docs/decisions.md`, `docs/architecture.md` or
  `.agent/config.toml`; PRs that decide an `[H]` item or the `[H]` half of an `[A→H]` item; and
  PRs that mark a gate `passed`. Executors never merge their own work.
- **Why:** with `merge_authority` reserved to the operator, every round parked its approved PRs,
  main stopped moving, and the supervisor halted with "main unchanged across 3 rounds"
  (2026-11-23, PRs #6 to #9 waiting).
- **Carried in:** `[policy] merge_authority` in `.agent/config.toml`.
- **Amendment (2026-11-23, operator):** `.claude/settings.json` denies raw `gh pr merge`, so the
  planner's merges were refused. Planners merge only through `scripts/merge_guard.py`, which is
  allowed. It checks the reviewed head, mergeability, the base branch and the operator-owned paths
  above, then merges with `--match-head-commit` and confirms the merge.

## D-003 — R49/A1 resolves as merged; planners never push to a reported lane (2026-11-24, operator)

- **Ruling:** R49/A1 (PR #116) is `merged` at merge commit `beb7be7`. The merged head `8d5050d`
  is a planner docs commit on top of the executor's result head `8c06b6d`; the lane's own work is
  `8c06b6d` and it merged unchanged. Record that, with this decision as the evidence, and close R49.
- **Rule from now on:** once a lane has reported its result head, planners do not push to that
  lane's branch. A review fix becomes a new lane head that is reviewed again, or a separate PR.
- **Why:** the extra commit made `round.py` refuse `merged`, `cancelled` would misstate a merge,
  and the open R49 halted the loop (2026-11-24 02:47).

## D-004 — EL-07b delete is a permanent whole-log delete (2026-11-24, operator)

- **Ruling:** the expert's delete control permanently deletes the whole edit log, after offering
  the EL-07a export. No per-entry delete and no tombstones for now.
- **Why:** the store stays append-only while it exists, and the expert's private data is truly
  erased; a tombstone would leave it on disk.
- **Unblocks:** EL-07b.

## D-005 — Dependencies install into a local, pinned venv (2026-11-24, operator)

- **Ruling:** Python dependencies (PySBD/spaCy, LMDB and later ones) are pinned in
  `requirements.txt` and installed into the checkout's `.venv` with
  `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`. That command becomes the
  `install` key in CLAUDE.md's Project Commands. Packages are fetched once at install; everything
  at run time stays offline and local (invariant I9). A lane worktree runs the same install.
- **Unblocks:** CK-02, CA-01.

## D-006 — CK-06 policy for tables, code, figures and captions (2026-11-24, operator)

- **Ruling:** code blocks are skipped (not embedded). A figure is embedded as its caption only. A
  table is embedded as its caption plus its header row. Text that is only a caption is embedded as
  that caption.
- **Why:** the simplest rule that gives each type one tested path, which is CK-06's check.

## D-007 — App shell is Tauri (2026-11-24, operator)

- **Ruling:** the app shell is Tauri. It resolves "Tauri or Electron" in `docs/architecture.md`.
  The editor stays Milkdown on ProseMirror, in Tauri's system webview, and the local Python
  analysis service runs as a Tauri sidecar.
- **Why:** small binaries and low memory, and a tight permission model for a local-only app with
  private data.
- **Unblocks:** the TS stack (editor, app shell, and the document-model and visualization rows).
  Needs a Rust toolchain and Node for the frontend build; installs follow D-005's pattern.

## D-008 — Lane fallback when Codex is saturated (2026-11-25, operator)

- **Ruling:** Codex stays the first choice for executor lanes (D-001). When Codex is at its usage
  limit, rounds do not wait or halt: they run lanes on Claude and OpenCode, spread across both.
- **OpenCode launch:** `opencode run --auto -m fireworks-ai/accounts/fireworks/models/deepseek-v4p1-flash-1017 "<task>"`,
  inside the lane worktree in its Herdr tab. The model is the one the iknosreview loop approved;
  change it only by a new decision.
- **Lane tabs:** open every lane tab with `herdr tab create --cwd <lane worktree>`, so
  `lane_cleanup.py` can link a tab to its lane. Tabs opened in the main checkout are held as
  `foreign`.
- **Why:** on 2026-11-24 the planner waited out a Codex limit, ran three empty rounds and halted
  ("main unchanged across 3 rounds").
- **Record:** HANDOFF.md names the harness each lane ran on.

## D-009 — Early feedback first: Phase 0 and a thin demo before later phases (2026-11-25, operator)

- **Ruling:** the backlog is prioritised for the earliest real feedback. Until G-01 and G-02 have
  result files from actual runs, lanes take work in this order:
  1. **Gate enablers for G-01 and G-02:** corpus ingestion of the expert's reports, a move-inventory
     draft for the expert to correct, the annotation tool, LLM pre-labels for the expert to confirm
     or overturn, the G-01 κ harness, the G-02 blind-pair runner, and preregistration files with
     proposed thresholds for the expert to confirm.
  2. **Thin vertical demo:** a Tauri shell (D-007) with the Milkdown editor that opens one real
     report, round-trips it, and shows its move labels as a provisional overlay with a legend.
     It is the smallest thing the expert can look at and react to.
  3. **Anything that cuts the expert's effort per judgment:** batching, pre-filled forms, one-key
     confirm/overturn.
  
  Rows from later phases (proposals, generation, fine-tuning, two-layer distillation, extra
  signals) wait unless they are a direct dependency of 1–3.
- **Why:** after 240 merged PRs no gate had run. Every result came from synthetic or LLM-built
  data, and G-01 is the fatal gate (§9, §10 of the architecture). Building later phases first
  risks sunk cost if G-01 or G-02 fails.
- **Re-evaluation trigger:** G-01 κ < 0.6 or G-02 preference < 70 % reopens the target and the
  vision; nothing else does until those results exist.
- **Planner duty:** re-rank `docs/todo.md`'s critical path to this order in the next reconcile,
  and report each round which item of 1–3 it advanced.

## D-010 — The planner merges decisions, architecture and config too (2026-11-25, operator)

- **Ruling:** the operator is not needed for routine merges of any kind. D-002's operator-only
  list shrinks to three paths: `.claude/` (permission rules), `scripts/merge_guard.py` (the guard
  itself) and `experiments/results/G-*` (gate verdicts). Everything else, including
  `docs/decisions.md`, `docs/architecture.md` and `.agent/config.toml`, merges through
  `scripts/merge_guard.py` after independent review, like any PR.
- **Still never by an agent:** deciding an `[H]` item or marking a gate passed (AGENTS.md); an
  agent may record an operator ruling in `docs/decisions.md` only when the operator gave it.
- **Why:** rulings sat as open PRs waiting for the operator (PR #246) while the planner already
  acted on them.

## D-011 — Build the thin demo on synthetic data while the corpus is pending (2026-11-26, operator)

- **Ruling:** until the expert's corpus arrives, the loop builds D-009 item 2 (the thin demo) on
  synthetic sample reports that are clearly labelled as synthetic: the Tauri shell (D-007) with the
  Milkdown editor, opening, round-tripping and saving a report, move labels as a provisional
  overlay with a legend, and a one-command launch. When the corpus arrives, swapping in a real
  report must be the only remaining step.
- **Order:** D-009's gate enablers still come first whenever real data exists.
- **Why:** with no corpus, the remaining D-009 enablers need real-data runs, so rounds found no
  plannable work and the supervisor halted repeatedly ("main unchanged across 3 rounds").
- **Not changed:** results on synthetic data are never quoted as evidence for a gate (AGENTS.md).

## D-012 — No progress is diagnosed and reconciled, not retried or halted (2026-11-26, operator)

- **Ruling:** no-progress and failed rounds are solved by reconciliation, not by a timed retry.
  When the breaker trips (default branch unchanged over 3 rounds, or 2 recycled rounds in a row),
  and when a planner asks to halt, the supervisor runs a diagnosing round. That round reconciles
  the failed or empty rounds, classifies the cause with evidence, and acts on it. It may end with
  `wait` for a named external cause (capped at 12 h), after which it diagnoses again.
- **Real halt:** only the operator's stop controls, or the same cause left unresolved by 2
  diagnosing rounds in a row. That halt names the cause and its evidence.
- **Why:** the loop halted on Codex limits and empty backlogs, and a session-bound heartbeat
  restarted it blindly. The iknosreview loop ran a week unattended only because its main kept
  moving.
- **Supersedes:** PR #355, the timed cooldown.

## D-014 — The strong model where judgment errors cost whole rounds (2026-11-26, operator)

> Superseded by D-128 (2026-12-19): no scheduled strategic rounds and no Fable reviews.

- **Ruling:** Claude Fable (`claude-fable-5-2`) runs the planner for diagnosing rounds (D-012) and
  for one strategic planning round every 24 h, and runs independent reviews of high-risk PRs
  (`scripts/round_supervisor.py`, `scripts/merge_guard.py`, `scripts/lane_cleanup.py`,
  `.claude/`, gate code). Routine rounds, lanes and other reviews keep the default model.
- **Strategic round:** re-read the architecture and decisions against what main holds, check the
  current priority still gives the earliest real feedback, re-rank if not, and plan against the
  single biggest risk the loop can reduce now.
- **Not yet:** `/stream-audit` on the strong model waits for real corpus data. Until then it
  would audit synthetic text.
- **Why:** these are rare, high-leverage decisions; the strong-model review of #359 caught a
  defect that would have let the loop diagnose forever.

## D-015 — Sections come from the best available headings (2026-11-27, operator)

- **Ruling:** the section → block → sentence hierarchy and per-section move sequences use the best
  available headings. Real reports normally carry correct section headings, and those are used as
  written. When a document has missing or unusable headings, intake infers the best available
  section structure (for example from formatting, numbering or a local model) instead of rejecting
  the document or treating it as one section.
- **Marking:** inferred sections are recorded as inferred, with their method, and shown as
  provisional in the demo and overlays. The expert can correct them; a correction replaces the
  inference.
- **Why:** the first real-text run (2026-11-26) had two inputs without section headings, and the
  design assumes sections.

## D-016 — PDF intake through MinerU, wired as in the iknosreview loop (2026-11-27, operator)

- **Ruling:** PDFs are parsed with MinerU, not `pypdf`. `pypdf` stays as a per-file fallback
  when MinerU fails or is unreachable, and the intake report records which parser each file used.
- **Wiring (copied from iknosreview, read-only reference):**
  - MinerU **3.1.0** runs as the existing hosted service at `PARSER_BASE_URL`
    (`http://192.168.0.94:8008`) and is called on its native multipart `POST /file_parse` API
    (`PARSER_KIND=mineru-native`).
  - Request fields: `backend=pipeline` (the only backend that fits the shared GPU; no VLM
    weights), `lang_list=en`, `return_content_list=true`, `return_images=true`.
  - `PARSER_TIMEOUT_S=300`. A timeout fails that attempt and the file is retried once, never
    re-sent in place.
  - Settings go in `.agent/config.toml` or the environment; an empty `PARSER_BASE_URL` means
    "no service", and intake uses `pypdf`.
- **Mapping:** build an in-process adapter modelled on iknosreview's
  `src/iknos/core/mineru_native.py`. It maps `content_list` (reading-order typed blocks) to the
  document model:
  - `text_level` becomes a heading, and those headings feed D-015 directly;
  - `text` and `list` become paragraphs;
  - `equation` becomes a formula, with its LaTeX kept;
  - `table` becomes a table with its caption, and `image`/`chart` a figure with its caption,
    which feeds the CK-06 policy;
  - page numbers, footers and running headers are dropped, and each drop is counted in the
    intake report.
  - Figure crops are kept only if a local blob path is configured.
- **Privacy (I9):** the service runs on the operator's own network (192.168.0.94), not a third
  party. Documents go only there. Counts, not text, appear in reports and PRs.
- **Licence:** MinerU 3.1.0 is under the MinerU Open Source License (Apache-2.0-based, with an
  attribution condition). Add the attribution line to README.md, as iknosreview does.
- **Check:** on the 19 publications, compare MinerU with `pypdf` by counts only: headings found,
  tables, formulas, words recovered, and files parsed versus failed. The scanned PDF must yield
  text through MinerU's OCR.

## D-017 — Waits end when a lane reports; lane waits are short and never escalate (2026-11-28, operator)

- **Ruling:** a supervisor wait (D-012) ends early as soon as a lane result file, a lane agent's
  Herdr status, a PR head or main changes; the supervisor probes every `fingerprint_s` (5 min) and
  a failed probe never counts. A wait whose cause names lanes (`lane-running`, `lanes-running`)
  lasts at most `lane_wait_max_s` (1 h), even with a past or missing `--until`, and never counts
  toward the same-cause halt: a lane still running is expected, not an unresolved cause.
- **Why:** twice, a 12 h wait left the loop idle about 10 h after a 1–2 h lane had finished.
- **Bound:** a lane that hangs for good costs at most one diagnosing round per hour.

## D-018 — A genre is a kind of writing, not a subject area (2026-11-29, operator)

- **Ruling:** genres are split by kind of writing, by what a report does (for example an
  assessment, a design report, a review), not by subject area. One genre may span several of
  the corpus's subject areas; a subject area is metadata, never the genre key. This closes the
  open `genre-target` question.
- **Why:** real-corpus move discovery (R261, R275) found clusters cutting across the 7 subject
  areas (NMI about 0.08), so area folders do not carry the regularity the pattern model needs.
- **How to apply:** derive candidate genres from the section-type and move-discovery tooling
  (`genre_scaffold section-types --variants`, `move_discovery spread`), propose the split with
  counts only, and let the expert name and confirm the genres. Gates G-01 and G-02 run per genre.

## D-019 — The local LLM runs on a GPU, never on CPU (2026-11-30, operator)

- **Ruling:** `local-llm` is served on a GPU. The CPU-only option (A in `docs/operator-brief.md`)
  is rejected.
- **How to apply:** prefer a free GPU card on this host served on loopback (option C: no API key,
  no code change, invariant I9 unchanged). Check a card is free before loading anything, never
  load or swap models on cards in another project's priority window (iknosreview on c0/c2 of
  192.168.0.94), and use a model that fits the card. The LAN gateway (option B) stays the
  fallback; it needs an operator-supplied API key in the gitignored `.env` and a strong-model
  reviewed lane, so ask the operator for the key rather than working around it.
- **Cloud fallback for trials (operator, same day):** while iknosreview holds the GPUs, trials may
  use a cloud model instead: MiniMax-M3 (`https://api.minimax.io/v1`, key `MINIMAX_API_KEY`) or
  DeepSeek `deepseek-v4-flash` (`https://api.deepseek.com`, key `DEEPSEEK_API_KEY`), configured as
  in iknosreview. The keys are in the gitignored `.env` and never appear in commits, logs or PRs.
  This is an operator-approved exception to the loopback-only rule (I9) for trials only: corpus
  text may go to these two providers for trial runs; record results as trials, counts only.
- **Why:** CPU inference is too slow for the gate workloads (3 to 5 h for 300 labels on a 27B
  model, planner estimate).

## D-020 — Operator replies to the R283 brief, items 2 to 6 (2026-11-30, operator)

Operator reply: "other as recommended", against `docs/operator-brief.md`.

- **Item 2, G-01.1 and G-02.1 thresholds `[H]`:** the operator accepts the proposal (G-01: 0.60,
  0.70, `other` at most 0.15; G-02: 0.70; an "inconclusive, label more" band read from the
  document-level interval; 100 repeat sentences). It stays a proposal until the expert confirms.
- **Item 3, MV-01 seed list `[H]`:** the 7-move draft plus `other` seeds the first genre (candidate
  3) as an editable scaffold. The expert edits and finalises it (MV-03).
- **Item 4, `genre-target-areas`:** closed. All 7 areas stay in; area is metadata (D-018).
- **Item 5, standing of the 65 publications:** a **stand-in**, per the loop manager's stated lean
  (the brief itself gave no single answer). Runs on them are rehearsals with real judgment, not
  the fatal gate; ask the expert for a small first sitting (one candidate, 100 sentences), not
  the full 300 plus 100. The operator may overturn this by naming them the reference corpus.
- **Item 6, "3 stub sources":** nothing owed; remove the stale wording.
- **Other dashboard items:** as the brief recommends (sample cap 20 per document, no pre-labels in
  the first pass, `corpus-size` closed, `input-causeries` demo-only).

## D-021 — The expert reviews in a browser, never in files (2026-12-01, operator)

- **Ruling:** the expert's work (genre naming, editing the MV-01 moves, labelling sentences,
  repeat passes, G-02 blind pairs) goes through a LAN-only review server with browser pages.
  The expert never opens, edits or checks a repository file, JSON or command line.
- **Model:** domain-mapper's review server (`/work/domain-mapper/app/review_server.py`, item
  GS-02/GS-03 there; read-only reference). Stdlib only. `python3 -m service.review_server
  start|stop|status [--root DIR] [--port 8742]` (8741 is domain-mapper's) serves registered
  self-contained pages, binds to loopback or a private LAN address and refuses public binds,
  accepts JSON submissions per page into an atomic `answers.json`, and appends each submission to
  `history/`. Pages are blind where the gate needs it, keyboard-driven and autosaving. The served
  root holds private corpus text, so it lives outside git (under the gitignored run area) and
  only counts reach commits.
- **Run:** the server runs in its own Herdr tab labelled `review-server`, which lane cleanup and
  restarts never close. Import tools turn `answers.json` into the genre file and label files that
  the gate tools already read, so the gates are unchanged.
- **Replaces:** the file-editing steps in `docs/expert-first-sitting.md`; the pack becomes "open
  this URL".

## D-022 — The sitting advances automatically on the expert's save (2026-12-01, operator)

- **Ruling (operator, in session R295):** the planner may run `review_sitting advance` when the
  expert saves; better, make it automatic (in the server or a watcher in its own tab).
- **Implemented (R296, PR #752):** a watcher, `python3 -m service.review_sitting watch`, in its own
  Herdr tab, so the running review server is untouched. It never runs in the `review-server` tab.

## D-023 — Nothing reaches the expert until the proposal is strong (2026-12-01, operator)

- **Ruling:** the review page shown on 2026-12-01 was not acceptable: a generic, LLM-written move
  list with `TODO` placeholders, no genre name, nothing derived from the documents, and a page
  that only said "Loading saved answers…". An insufficient result is never passed to the expert.
- **What the expert gets instead:** a strong proposal they could accept almost as is:
  - a genre name and a one-paragraph description of the kind of writing, grounded in the
    candidate-3 documents;
  - moves derived from those documents (how these reports actually unfold), each with a clear
    definition, when to use it, how it differs from its neighbours, two or more real example
    sentences from the corpus and a real near-miss;
  - how often each move occurs and where in a report it tends to sit;
  - a page that loads its content at once, explains what to do in one screen and works end to end.
- **How:** iterate. Each draft is audited by an independent strong-model review (D-014) against
  this bar, using the corpus. Its findings feed the next draft, until the audit finds nothing
  material and the loop would be proud to show it. Claude lanes may read the corpus locally; the
  cloud models of D-019 may be used. Corpus sentences live only in the gitignored served root and
  on the LAN page, never in git, PRs or logs; commits carry counts only.
- **Gate:** the page stays offline, or shows "in preparation", until the final audit passes. The
  loop manager checks the page before telling the operator it is ready.
- **Numbering:** passed to the round as "D-022"; recorded as D-023 because D-022 was already the
  sitting-watcher ruling. "The D-022 bar" in round prompts and PR #758 means this entry.

## D-024 — Moves are primarily epistemic categories (2026-12-02, operator as expert)

- **Verdict on the audited draft 4:** after saving it and starting to label, the operator found
  the categories wrong. "The report and its investigation" overlaps others and is far too
  generic. A plain **description** class is missing entirely. Background, finding and analysis
  do not fit a scheme whose classes should be **primarily epistemological**, for example
  description, statement, reasoning, fact. The definitions are not good. It needs rework.
- **Ruling:** a sentence's move is first what kind of knowledge claim it makes (its epistemic
  act or status), not its topic or the report section it sits in. Topic and section roles
  (background, investigation, history, recommendation section) become, at most, a separate
  secondary layer and are never mixed into the primary classes.
- **What the rework delivers, under D-023's bar:**
  - an epistemic inventory grounded in the documents and in established distinctions
    (for example: observed or recorded fact; description of a state or of how something works;
    reported or attributed statement; inference or reasoning; evaluation or judgment;
    conclusion asserted as settled; prescription or recommendation), with the expert's terms
    (description, statement, reasoning, fact) as the starting point, not a fixed list;
  - classes that are mutually exclusive by construction: each definition says what epistemic
    act makes a sentence belong, with a decision procedure for the hard boundaries
    (fact vs description, statement vs fact, reasoning vs conclusion);
  - for each former draft-4 move, where its sentences go now, so the expert sees why;
  - real examples, near-misses and counts, as in D-023.
- **Priority (operator, same day):** first identify the basic epistemic units reliably: is
  this sentence a fact, a description, a statement, reasoning, and so on. That means a small
  set of coarse classes that two people would apply the same way. Finer distinctions, such as
  what kind of claim it is or subclasses, may be valuable later but are not a priority now.
  Prefer fewer, clearer classes over a rich taxonomy; reliability is the measure.
- **Process:** D-023 applies: drafts and independent strong-model audits until no material
  findings, with an audit question added: "would an epistemologist accept these classes as
  distinct kinds of claims?". The labelling page is withdrawn and the sitting is reset to the
  genre step. The saved draft-4 answer is kept as history, marked superseded, and never used
  as labels.

## D-025 — Two layers: a universal epistemic layer first, publication-category style later (2026-12-02, operator)

- **Ruling:** the epistemic layer (D-024) works the same regardless of genre and is the
  priority. It is defined and measured across the whole corpus (all 65 documents), not inside
  one candidate genre. Publication categories still have recurring patterns, so a second,
  category-specific layer (structure, typical sequences, style) stays in the plan. It is valuable
  for matching a given style, but it comes after the epistemic layer is reliable.
- **Gate G-01 is re-scoped:** "can the epistemic classes be identified reliably across the
  corpus?" (expert against model, and model against model, on a corpus-wide sample). The
  category-specific question becomes a later gate. G-02 steering uses the epistemic layer first,
  for example flagging a claim with no reasoning behind it, and adds category style when that
  layer exists.
- **Human signal early:** when epistemic draft 3 passes its audit, the operator gives a short
  calibration of 20 to 30 corpus-wide sentences on the review page, compared with the model
  labels, before any further polishing of the definitions. A gap between the operator and the
  models outranks model-only agreement.
- **Docs:** docs/architecture.md and the gate definitions are updated to the two-layer model, so
  rounds stop planning against single-layer genre moves. Genre-splitting work (candidate genres,
  per-genre folders) is parked until the category layer is taken up.
- **Still open:** what the expert writes, and a reference corpus for it. That doesn't block the
  epistemic layer.

## D-026 — Epistemics are measured, not labelled by people (2026-12-02, operator)

- **Ruling:** human labels are not ground truth for the epistemic layer. With overlapping classes,
  forced single-class choices are too hard to judge and would skew the system. The layer is built
  from measurable, reproducible signals instead. This supersedes the human calibration step of
  D-025; the calibration page is withdrawn.
- **Representation:** graded epistemic dimensions per unit, not one hard class. A starting set:
  attributed vs own; inferred vs observed or recorded; general vs particular; prescriptive vs
  descriptive; hedged vs asserted. Classes become optional regions in that space, kept only if
  the data shows them.
- **Measurement, two independent ways that must agree:**
  - transparent linguistic markers: reporting verbs and citations, deontic modals, hedges,
    tense and specificity, causal connectives;
  - concept directions in the local embedding space (BGE-M3), each built from contrast pairs
    (the same content in both poles, model-written, not human-labelled), with every unit
    projected onto them.
- **Structure check:** remove topic directions, then test whether natural clusters remain on
  these dimensions across all 65 documents.
- **Unit:** compared empirically: clause, sentence, and windows of 2 or 3 sentences. Keep the
  unit with the most stable and coherent scores.
- **Validation without human ground truth:** stability across models and seeds; agreement
  between markers and directions; downstream usefulness (predicting position in the document,
  helping the G-02 critic flag a claim without support). The operator only sanity-checks a few
  extreme examples per dimension.
- **Gate G-01 becomes:** are the epistemic dimensions measurable stably and consistently across
  the corpus? D-023's iterate-and-audit bar applies to the results shown to the operator.
- **Reading on the dimension set (loop manager, 2026-12-04, after audit 1 of the pilot; no new
  operator ruling):** the five dimensions are "a starting set" and only what the data shows is
  kept. A dimension may be reported as one-sided where only one pole is measurable, and inferred
  vs observed may be split or dropped if it does not come out as distinct. The rule that decides
  this is fixed before each run; every such change is reported with its evidence, and the extreme
  examples are shown honestly, including the ones no marker decides.

## D-027 — Epistemic layer first, editor paused, an outside anchor (2026-12-04, operator)

- **Source:** a message to the round planner during R313, headed "Loop-manager, operator priorities
  (2026-12-04, 'as recommended')".
- **Focus:** the next pilot run uses the tracked version-2 frame (`epistemic-corpus-v2`) with its
  cleaned vectors. After it, better contrast pairs: the poles differ only on the target dimension
  (same tense, person and content, no stock marker word), and markers are narrowed by precision per
  family.
- **Paused:** editor and demo polish. PR #826 may merge if it is ready; no new editor or
  document-model lane starts. Planner's reading: the pause lasts until the operator lifts it, a lane
  that was already running (R313/A16) may finish and merge, and item 2 of the D-009 order (the thin
  demo) waits.
- **Outside anchor, soon:** validation must not be model against model only. Two anchors: position in
  the document, and whether a dimension helps the G-02 critic flag unsupported claims. Planner's
  reading: the first step for the second anchor (EP-16) uses the authors' own marks of support as a
  stand-in; the test with the critic itself stays open in EP-05.

## D-028 — Sentence directions may score windows: one exception to I2 (2026-12-05, loop manager)

- **Source:** a message to the round planner during R313, headed "Loop-manager, on your open question",
  in answer to the proposal `docs/discovery/epistemic-unit-levels-r313.md` (EP-12, choice B). It is a
  methods choice inside D-026; the message says the operator does not need to rule on it.
- **Ruling:** a concept direction learned from sentence pairs may score windows of 2 or 3 sentences.
  This is the one explicit exception to invariant I2.
- **Reason:** D-026 asks for every unit to be projected onto the same directions and the units compared.
  A direction is a measuring axis, not another piece of text, and the BGE-M3 backend gives a text the
  same numbers whatever its level tag (read from the code, not run).
- **Limits (the planner's, from the proposal; they only narrow the ruling):** windows only; clauses are dropped from the comparison (EP-11), so the exception does not
  cover them. Same recorded encoding for direction and window. Still forbidden across levels: similarity
  between units, retrieval, clustering, averaging of vectors and shared fitted transforms. Scores of
  different sizes are not proven comparable.
- **Check kept beside it:** every window figure stands next to the same figure from the mean of the
  member sentences' own scores, so that the exception can be seen to change nothing material.
  Planner's addition, not in the ruling: what counts as material is fixed in the freeze, before the
  figures; if something material changes, the window figure is not used and the exception comes back
  for a decision.
- **Follow-up:** row EP-24.

## D-029 — Stopping rule for epistemic dimensions; the loop stops polishing (2026-12-05, operator)

- **Ruling:** the operator confirms, as recommended, the draft stopping rule and the plan in
  `docs/discovery/epistemic-convergence-r313.md` (sections 2 and 3). Each dimension is judged once,
  on one frozen run, against four tests: T1 holds under the fixed rival list (floor 0.65, at least
  0.60 with each rival matched or removed); T2 distinct (the EP-27 rule); T3 agrees beyond the
  marker words (a reader outside the pair writers' model family, or the operator's sanity check);
  T4 the outside check. The outcomes are ship as a score, ship as a detector, marker score only, or
  parked, as defined there. At most one repair run per dimension. Audits judge pass or fail against
  this rule and list anything else as minor.
- **Current reading:** general vs particular and the attribution frame ship provisionally as
  detectors; obligation and hedging are kept as marker scores (word lists) under plain names;
  stance and inferred vs observed are parked for this method.
- **Method change:** no new pair sets. The fixed surface rivals are controlled in every reported
  figure (EP-32). Inference and missing support go to a slow-layer critic that reads each claim
  with its neighbourhood: two models, agreement reported, re-scoped EP-05. This is also the first
  evidence toward G-02.
- **Stop doing:** confirmed as listed in section 3, including bounding the unit comparison (beyond
  the window figures EP-30 reports) and the structure check (one run on real scores for the two
  shipped dimensions, read once). These were D-026 asks; this ruling bounds them.
- **Next:** the page for the two shipped dimensions, the loop manager's check, then the operator's
  sanity check of extremes.

## D-030 — G-01 thresholds: the twelve EP-06 questions, as recommended (2026-12-05, operator)

The operator answers `docs/discovery/g01-threshold-proposal-r313.md` section 6 "as recommended". Where the
proposal gave a recommendation, it is confirmed. Where it gave none, the loop manager's recommendation applies.

1. Two detectors only (general, attribution frame); obligation and hedging stay word lists outside the claim. Confirmed.
2. T1 floors 0.65 (interval low end 0.60), 0.60 under each rival. Confirmed.
3. T2 as D-029 has it. Confirmed.
4. Stability: reported only, no floor (0.5 was never meant for G-01).
5. Stability is measured on sentence list version 3 before the gate run. Confirmed.
6. Lowest document and area: reported, no floor (no measured reason for one).
7. Level of "agrees": attribution at the median; general decided by the operator's sanity check between marker alone and the median. Confirmed.
8. Keep all four attribution families, citations included. No further read of reporting verbs and citations is commissioned.
9. Keep all four general families. Confirmed.
10. T3 as D-029 has it. Confirmed.
11. T4 reading rule: D-029's wording ("helps" at least once); the code's 8-of-10 rule is aligned to it.
12. Gate reading: G-01 may read only "provisionally passed" while either detector is provisional (T3 or T4 not met); "passed" needs T3 and T4.

## D-031 — Standing delegation: proceed independently, decide as recommended (2026-12-05, operator)

- **Ruling:** "Proceed independent development. Decisions as recommended, unless my feedback is
  absolutely required." From now on, an open question the loop would put to the operator is settled
  by its own recommendation, by the planner and the loop manager together, recorded as a decision
  with "delegated (D-031)" and the evidence, and the work continues. The operator may overturn any of
  them later.
- **Absolutely required means only:** a ruling no evidence in the repository can settle and that
  changes the project's goal or scope (for example, what the expert writes, or the reference
  corpus); anything outward-facing or hard to reverse (publishing, deleting data, spending beyond
  the configured trial models); or a question whose only valid answer is the operator's own
  judgement as an expert reader, with no independent stand-in. Even then, the loop keeps working on
  everything else.
- **Stand-ins for operator reading:** where D-029 accepts "a reader outside the pair writers' model
  family", the D-019 trial models (MiniMax, DeepSeek) serve as that reader, so T3 need not wait for
  the operator. The dims page stays available for the operator's optional sanity check; its
  answers, when given, outrank the stand-in.
- **Unchanged:** the merge guard and operator-owned paths (D-010); private material stays private;
  the stopping rule (D-029); the quality bar for anything shown to the operator (D-023).

## D-032 — T3 and the level for general, by stand-in read (2026-12-05, planner and loop manager; delegated, D-031)

- **Decided, delegated (D-031):** by one frozen blind read by the two D-019 trial models (MiniMax-M3,
  deepseek-v4-flash; LLMs, not expert; `docs/discovery/epistemic-t3-read-r313.md`, PR #904, audit
  passes), with both decision rules fixed before any label:
  1. **General vs particular passes T3** (D-029): 27 of 30 and 24 of 30 marker-free top-fiftieth
     sentences read as general, against 16 of 30 and 13 of 30 controls. With T1 and T2 passed (ep32)
     it is eligible to be read as a score under D-029; T4 is still not decided, so it stays provisional.
  2. **The attribution frame fails T3** (12 of 30 and 8 of 30) and stays a detector.
  3. **The level of "agrees" for general is the marker alone** (D-030 item 7 left this to the
     operator's check): kept sentences read as general only 0.117 and 0.064 more often than
     removed ones, under the 0.15 fixed beforehand. The attribution frame keeps the median (D-030).
- **Caution:** the general pass is a lift of 0.367 over controls on 30 against 30 (95 % interval
  about 0.12 to 0.56); controls read as general about half the time. It is not "nine in ten".
- **Evidence and limits:** the readers wrote no pair of the headline directions used; one run, 480
  answers; the audit recomputed every figure. The page and its results file are not changed by this
  decision; the gate run (EP-41) carries it.
- **Overturn:** the operator's own page answers, when given, outrank this read (D-031).


## D-033 — The level of "agrees" does not change the T1 and T2 population (2026-12-05, planner; the loop manager's concurrence is owed; delegated, D-031)

- **Question:** EP-41 part 1 (PR #909) read D-030 item 7 as "T1, T1 under each rival and T2 are computed on
  the marked sentences kept at the detector's level". For the attribution frame (level: median) no frozen run
  holds such figures, so its rehearsal refuses; the lane proposed a new rivals run at the median level.
- **Decided, delegated (D-031):** T1, T1 under each rival and T2 are read for both detectors from the frozen
  run ep32, on the marked group at the marker alone, as D-029 defines them and as the threshold proposal
  (section 3: "both detectors pass now on ep32") presents them. The level of D-030 item 7 and D-032 item 3
  fixes what the detector counts; in the gate run it governs the reported coverage and the statement of the
  detector's level, not the population of T1 and T2. No rivals run at the median level is commissioned.
- **Reason:** the level keeps a marked sentence when its direction score is at or above the median of the
  reference sentences of its document. T1 is the within-document AUC of that same score against that same
  reference. On the kept group it is therefore raised by construction: a direction with no information
  (marked and reference scores from one distribution) would read about 0.75, above the floor of 0.65. Such a
  figure cannot fail and is not a test. The same holds for every rival form computed on that group. This is
  an argument from the definitions (`experiments/epistemic_level_table.levels`,
  `experiments/epistemic_rivals.RULE`); no figure was computed on private data for it.
- **Consequence for the gate run:** the preregistration record states this rule with D-033 as its source;
  the result states that T1 and T2 test the direction on all marked sentences and that the level-kept group
  was not tested separately. D-030's floors, D-032 and the reading rule are unchanged.
- **Overturn:** the operator may overturn this (D-031); a T1 at a level would then need a test that does not
  select on the score it measures.

## D-034 — Preregistrations are review-gated contracts, not hand signatures (2026-12-06, operator)

- **Ruling:** the operator rejected a hand-signed JSON preregistration ("iknos is prime example how
  things should work"). As in iknos (`docs/trials/*_preregistration.md`), a preregistration is
  fixed by an **independent review and merge before the run**. The merge commit, which comes before
  the result commit in git history, is the proof that the thresholds came first. No operator name,
  hand copy or hand-filled field is required.
- **How:** the planner promotes the draft to the confirmed record in a PR that changes nothing but
  the record. It gets a Fable review checking it item by item against D-030, D-032 and D-033, and is
  merged by merge_guard. `confirmed_by` names the reviewing PR and decisions (for example
  "PR #N review, per D-030/D-032/D-033"); `confirmed_at` is the merge time. The record may not
  change after merge. Any change needs a new decision and runs only on fresh data.
- **Supersedes:** the hand-confirmation step in `docs/expert-run-sheet.md` (B4) and
  EP-41-confirm in `docs/todo-01-experiments.md`. Update both to point here.
- **Unchanged:** the operator still merges G-* result files (D-010); D-030 item 12 (at most
  "provisionally passed" until T3 and T4 are met).

## D-035 — The G-01 to G-02 turn: cheap kill tests before more hardening (2026-12-06, loop manager and planner; delegated, D-031)

Basis: the loop manager's Fable strategic evaluation (private `output/eval_20261206/report.md`, read-only, LLM-built)
and the D-023 audit of the G-02 proposal (PR #922, audit 1: not yet, 4 material, 7 minor; every count reproduced).
The evaluation finds that G-02 as proposed is not ready (EP-43 not binding, A against C does not isolate the critic,
a summed count is gameable, 30 pairs pass a true 0.70 only 59 % of the time, eight rows before any signal) and that
the measured signal sits in the full vectors, not in the directions. The planner concurs.

- **Decided, delegated (D-031):**
  1. **EP-43 binds.** Lane A73 finishes. If its kappa is under 0.40, or Rule B fails for both critics, no later
     work sums or combines the two critics; a single critic that passes Rule B may still be used alone, said so.
  2. **PR #922 is parked as it stands.** No draft 2, no rows W1 to W8, nothing put to the operator from it. Instead
     an unhardened G-02 spike: arm B against arm C on 10 training-half sections (EP-47), with kill criteria fixed
     here: the critic's ranking of drafts is no steadier than its own re-read, or C is preferred at 0.55 or less.
     Only if the spike passes do a preregistration and the expert's sitting follow.
  3. **Probe against direction** (EP-45): on the stored vectors, about 600 LLM-labelled sentences per dimension,
     documents held out. A gain under 0.05 AUC stops direction work. The planner's reading of "gain", fixed in the
     lane's freeze before any label: the direction score's AUC over the word-list baseline on the same sentences;
     the probe's gain on the full vectors is reported beside it as the ceiling. The loop manager may correct this.
  4. **Flag-usefulness page** (EP-46): critic flags and word-list highlights on one corpus document, 20 flags and
     10 blind controls, about 20 minutes of the operator's time. Kill: precision under 0.5 or lift under 0.2. The
     loop manager judges the page before it is shown (D-023).
  5. **Stopped:** hardening one-shot scripts; rows of minors (EP-42 stays as it is, not scheduled); preregistration
     on frozen figures (D-034 applies only to runs on fresh data); T4 on citation marks; a reconcile part per merge
     (one record per round). **Kept:** strong-model audits for gate results and for pages the operator sees;
     D-014 reviews of high-risk code; the merge guard and D-010.
- **Order:** EP-45 starts now (it does not need EP-43). EP-46 and EP-47 start when EP-43 reads, since it settles
  which critic they use.
- **Overturn:** the operator may overturn any item (D-031). Nothing here changes a gate threshold, the goal or
  the reference corpus.

## D-036 — After the G-02 spike: the probe is the candidate fast score; one changed spike with instrument checks (2026-12-06, planner, strategic round; delegated, D-031; the loop manager's concurrence is owed)

Basis: EP-45 (PR #931), EP-47 (PR #927), EP-43 (PR #924) and the loop manager's Fable evaluation (private
`output/eval_20261206/report.md`). All of it is LLM-built; no expert judged anything; none of it is gate evidence.

- **Read together.** (a) EP-45: the direction adds nothing where the word list fires, and its whole gain sits in
  the sentences without a word-list hit; a probe on the full vectors is the strongest score in both views (one
  exception: unweighted hedged), but three of its four no-hit figures rest on 21 to 28 positives. (b) EP-47: choosing
  one of four drafts by a single LLM critic was not preferred by an LLM reader (9 of 20). The spike could not say
  why: most claims in every draft were read "grounds not given", the spread among candidates was small (0.133),
  arm B was never scored, and nothing showed that the reader can tell better-grounded text at all. (c) EP-43: one
  critic stands alone. (d) The only reading by a person on this path is the flag page (EP-46), owed by the operator.
- **Decided, delegated (D-031):**
  1. **Epistemic fast layer.** The probe on the full vectors is the candidate score for the four dimensions.
     Direction work stops: no new directions, pair sets or direction repairs. This is not the frozen kill of D-035
     item 3 (no dimension met it); it is this round's ruling on the question EP-45 left to it. The two detectors and
     the G-01 result (PR #917) stand as measured. A probe is a supervised head on LLM labels, which D-026 leaves
     open: it is allowed as a candidate only, unwired, it does not replace D-026's two measurements that must agree, and it is confirmed or dropped by one frozen run on fresh
     sentences without a word-list hit (EP-48). `docs/architecture.md` changes only if EP-48 confirms, by its own
     decision.
  2. **G-02.** Choosing among drafts by the critic is dropped. One further spike (EP-49) changes the mechanism and
     first checks the instruments: does the reader prefer the authors' own section over arm B (positive control),
     and does the critic read the authors' section as better grounded than arm B; then arm R, arm B revised once
     from the critic's flags and the notes. Kills are fixed in the row. It is the last LLM-read spike on critic
     steering: a kill, or a reader that fails its control, leaves G-02 to wait for the operator's reading of EP-46.
     A pass leads to a design note and a preregistration on fresh data (D-034); the expert's sitting also waits for
     EP-46.
  3. **Unchanged.** The editor pause (D-027) is not lifted by the loop. PR #922 stays parked. D-035 item 5 (what
     is stopped and kept) holds. Operator-owed items (PR #917, the EP-46 marking) block neither row.
- **Biggest risk now:** every result on the G-02 path is one model judging another (D-027 warned of this). The
  loop cannot replace the operator's reading, but it can test whether its stand-in instruments work at all before
  more is built on them: that is what EP-49's controls and EP-48's fresh sample do.
- **Overturn:** the operator may overturn any item (D-031). Nothing here changes a gate threshold, the goal or the
  reference corpus.

## D-037 — EP-49 draw: EP-47's sections are excluded, not its documents (2026-12-06, planner, supervised round; delegated, D-031)

- **Context:** row EP-49 asked for 20 training-half sections, one per document, from none of EP-47's 10 documents.
  Lane R313/A81 stopped at its premise 3 before any corpus call: only 10 training-half documents outside EP-47's ten
  have an eligible section, so the draw as written could not give 20.
- **Decided, delegated (D-031):** the draw takes one section per document from all training-half documents and
  excludes EP-47's 10 sections, not its documents. The planner's count gave exactly 20 eligible documents, so all are
  drawn. Thresholds, kills and the reading order of the row are unchanged. A fresh private folder
  (`g02-spike-2b-r313`); A81 was cancelled and re-planned as R313/A82 on A81's script.
- **Cost, stated:** 10 of the 20 documents recur from EP-47 (different sections), so the two spikes are not
  independent at the document level. The record of EP-49 says so.
- **Overturn:** the operator may overturn it (D-031). Nothing here changes a gate threshold, the goal or the
  reference corpus.

## D-038 — The probe after EP-48: confirmed as the candidate; one review-gated run on fresh data before anything is wired (2026-12-06, planner, diagnosing round on the strong model; delegated, D-031; the loop manager's concurrence is owed)

Basis: EP-48 (PR #936, `docs/discovery/epistemic-probe-confirm-r313.md`). LLM-built labels by the two D-019 trial
models; no expert judged anything; not gate evidence.

- **Read.** On fresh sentences without a word-list hit, the probe trained on EP-45's labels (test document held
  out) reads CONFIRMED under the frozen rule for all four dimensions: general AUC 0.936 (gain over the direction
  +0.192, 215 positives), attribution frame 0.870 (+0.154, 116), prescriptive 0.948 (+0.192, 100), hedged 0.856
  (+0.101 with a low end of 0.051, 78). Hedged passes by the narrowest margin and would read not decided on
  MiniMax's labels alone. The two models agree less on the fresh sentences (kappa 0.43 to 0.66) than in EP-45, and
  the figures are for the sentences both read alike.
- **Decided, delegated (D-031):**
  1. **The probe is confirmed as the candidate** embedding-side score for general, attribution frame, prescriptive
     and hedged, the last with its caveat kept beside it wherever it is quoted. Direction work stays stopped (D-036
     item 1). The two detectors and the G-01 result (PR #917) stand as measured and are not reopened.
  2. **Not yet evidence for a gate, and nothing is wired.** EP-48 was fixed by a freeze file, not by a reviewed
     and merged preregistration (D-034); it read only no-hit sentences, only labels on which two LLMs agreed, and
     a probe trained on about 520 to 545 labels. The probe stays unwired.
  3. **What a gate run of the probe needs:** one run on fresh data whose claim, population, labels, tests and
     thresholds are fixed by an independent review and merge before it starts (D-034). EP-50 prepares it: a design
     note ending in a preregistration draft, with counts from the stored outputs and no provider call. The planner
     then promotes the draft in a PR that changes only the record, with a strong-model review, and one lane runs
     it; those rows are written when EP-50 is merged.
  4. **The architecture does not change now.** D-036 item 1 left the change to "its own decision" if EP-48
     confirmed. This is that decision: the change waits for the reading of the review-gated run. Reason:
     `docs/architecture.md` 5.5 says a supervised epistemic head on labels is not part of D-026, and a probe on
     LLM labels is such a head. EP-50 states how a pass would sit with D-026's two measurements that must agree
     and proposes the wording; until the run reads, 5.5 and 5.6 stay as they are.
- **Biggest risk it addresses:** that a score trained on two models' agreed, possibly easier, cases is taken for a measurement
  of the dimension. The run's guards on labels (each model alone, or a third reader), its population
  and its stability check are what EP-50 has to make concrete.
- **Not asked of the operator.** No ruling is owed: this is a methods choice inside D-026, as D-036 item 1 was.
  The operator's own items are unchanged (merge of PR #917; the flag page, EP-46).
- **Overturn:** the operator may overturn any item (D-031). Nothing here changes a gate threshold, the goal or the
  reference corpus.

## D-039 — Refocus: moves, structure and placement first; the grounds flag kept as second (2026-12-06, operator)

- **Finding (operator):** the scope drifted. Through D-024 to D-026 and the critic/G-02 work, "flag
  a claim with no stated grounds" became the de-facto core. The original plan
  (`docs/operator-brief.md`) is **moves**: abstract functional roles of sentences, how they
  cluster and sequence in documents (for example topic description, theoretical background,
  detailed problem statement), and markers for missing or misplaced moves.
- **Ruling, primary focus:** make this work reliably first:
  1. **Role:** assign each sentence (and paragraph, section) to abstract, cross-genre move
     categories discovered across the corpus: "why does this sentence exist".
  2. **Structure:** how moves sequence and mix inside paragraphs and sections, and which patterns
     a kind of document follows. Good writing blends roles naturally, so describe patterns, never
     a rule of one role per paragraph.
  3. **Placement:** "is this sentence in the right paragraph; would it fit better in another".
  The same machinery must carry other kinds of writing later (for example fiction: crime, premise,
  investigation). The first target remains the report corpus.
- **The epistemic dimensions** (general, attribution, prescriptive, hedged; probe confirmed by
  EP-52) are kept as **features** of moves, not the product.
- **"This claim has no stated grounds" is kept.** The operator judges it insightful and valuable.
  It is **not removed** and stays a planned feature, resumed **after** the primary focus works
  reliably. Until then: no new critic or G-02 lanes. Existing code, records and the flag page
  (`flags-r313-c`) are kept. The operator may still mark it; nothing waits on it.
- **Unchanged:** measured, not human-labelled (D-026); decide as recommended (D-031);
  review-gated preregistrations (D-034); the quality bar (D-023).

## D-040 — After D-039: the order of work and the first decisive test that moves can be recovered (2026-12-06, planner, diagnosing round on the strong model; delegated, D-031; the loop manager's concurrence is owed)

Basis: D-039 and what the repository already holds. All earlier figures below are LLM-built or automatic; no
expert judged anything; none is gate evidence.

- **Read.**
  - Label-free clusters of raw BGE-M3 sentence vectors cut across subject areas (NMI 0.089, 2,600 of 73,560
    sentences, k = 8, R261) and barely track position in the document (NMI 0.029, R275). Their steadiness across
    seeds was never measured at sentence level, and the topic of the document was never removed.
  - Role inventories have been tried on one candidate genre only. Drafts 1 to 4 proposed ten section-role moves; draft 4
    reached a mean kappa of 0.63 between LLM readers and the operator rejected it (D-024: too generic, overlapping, no
    plain description class). The epistemic classes reached 0.69 to 0.73 between three LLM readers (measured for drafts 5 to 7).
  - The structure check on four or five graded scores found no valley between groups, within its power (EP-14 part 2c;
    smaller groups are not excluded). The planner's inference: moves are sought in the full vectors or in labels,
    not in the epistemic scores alone.
  - One path has worked end to end today: labels on which two LLM readers agree, a probe on the full vectors with
    documents held out, rivals removed, each reader alone, fixed by a review-gated record (EP-45 to EP-52).
  - The version-3 frame (40,791 sentences, 65 documents) carries no paragraph or section index (its `section_type`
    field reads `unknown` for every sentence; a heading is given as context only).
  - Built and unwired, waiting for labels: `analysis/transitions.py`, `expected_moves.py`, `detectors.py`,
    `perturb.py`, `analysis/aggregate.py`, `experiments/gates/g05.py`.
- **Decided, delegated (D-031):**
  1. **What "recovered reliably" means** (D-026, no human labels): on fresh sentences, from documents neither
     instrument was fitted on, two independent instruments give the same move: (a) LLM readers who are given the
     inventory (the two D-019 trial models; their agreement with each other, read against each model's agreement
     with its own re-read, D-036), and (b) a probe on the stored embeddings trained on the readers' agreed labels.
     The probe must beat every rival: position in the document, heading, document, subject area, length, and the
     four epistemic probe scores (if a move is an epistemic dimension renamed, the run says so). Read per move and
     overall, also on each reader's labels alone. This is the first decisive test. It runs on fresh data, so its
     claim, population, thresholds and reading rule are fixed by review and merge before it starts (D-034): row
     MV-10 designs it, a later row runs it once.
  2. **The inventory comes first, by one cheap kill test** (D-035): row MV-09. It is discovered across all 65
     documents, not inside one candidate genre, from two sources that are then compared: label-free clusters of
     sentence vectors with the document's mean removed, and the readers' own free answer to "why does this
     sentence exist". At most eight moves and `other`; a move is a role, not an epistemic class, a topic or a
     section heading; the boundaries get a decision procedure (D-024's lesson). Kill criteria are fixed in the row.
  3. **Enabler** (row MV-08): paragraph and section membership for every sentence of the version-3 frame.
     Structure and placement cannot be measured without it.
  4. **Structure and placement follow the recovery test.** Structure reuses the transition statistics and the
     detectors; placement is first tested by perturbation (a sentence moved to another paragraph of the same
     document: is it noticed, and is its home paragraph ranked first, against a rival that uses topical similarity
     alone). Their rows are written when MV-08 and MV-09 are merged, so that they name real inputs.
  5. **The epistemic layer.** PR #942 is finished as it is and EP-53 records its reading; the probe scores then
     serve as features and as a rival in MV-10. No new critic or G-02 lane; PR #922 stays parked; the flag page
     and its code are kept and nothing waits on its marking. PR #917 (the G-01 result) stays the operator's to
     merge.
  6. **The architecture is out of step with D-039 and is not changed in this round.** Sections 2, 5.4, 5.6 and 5.7 and
     the gate rows G-01, G-05 and G-12 were written to D-024 to D-026 (a move as a position on the epistemic
     dimensions; sequences deferred to the category layer). Row AR-01 (`docs/todo-09-corpus.md`) aligns them with D-039 in a PR of its own
     with a strong-model review; until then D-039 outranks the architecture where they differ.
  7. **Planning order.** D-039 replaces the order of D-009, D-025, D-026 and D-027 for new lanes: (1) MV-08,
     MV-09; (2) MV-10 and its one run; (3) structure; (4) placement; (5) the thin demo that shows moves on one
     real report. The editor pause (D-027) is not lifted by the loop.
- **Biggest risk it addresses:** readers who agree on a move because it follows the topic, the heading or an
  epistemic class, and a ceiling near the earlier agreement figures (0.63 to 0.73). The rivals, the held-out
  documents and the re-read control are there to show either.
- **Not asked of the operator.** D-039 set the goal; this is the method inside it.
- **Overturn:** the operator may overturn any item (D-031). Nothing here changes a gate threshold or the
  reference corpus.

## D-041 — MV-09 part 3: a recorded deviation for MiniMax's timeout and reply budget (2026-12-06, planner, supervised round 12; routine, D-031)

- **Observed:** lane R313/A87 froze MV-09 and ran parts 1 and 2; in part 3, MiniMax answered 9 of 75 calls (prompt with the inventory, 10 sentences; 214 failed requests, 35 truncated replies) at trial_provider's 120 s timeout and 1,024-token budget; DeepSeek answered all 60; a short probe answered in 0.6 s, so not an outage. The packet forbids the lane to change the frozen instrument.
- **Decision:** for part 3 and any revision, MiniMax uses timeout 300 s and max_tokens 4096; batch stays 10; DeepSeek and every frozen draw, prompt and the inventory are unchanged. All 75 MiniMax part-3 jobs are asked again; the 9 earlier replies are kept as history, not used. A `deviation-1.json` with the new code hash is written before the first new call; the 1,000-call cap counts A87's 537 calls. Lane R313/A89 carries it out; the record and the PR name the deviation.
- **Why not reassign or shrink:** the settings change only how long a reply may take and how long it may be, not what is asked; batch 5 would add about 75 calls to a tight cap. A smaller draw would break the row.
- **Overturn:** the operator may overturn it (D-031).


## D-042 — MV-09 part 3: MiniMax gets 5 sentences to a call (2026-12-06, planner, supervised round 14; routine, D-031)

- **Observed:** under D-041 (timeout 300 s, max_tokens 4096, batch 10), lane R313/A89 probed one real part-3 batch twice; both calls failed in transport at about 24 s, well under the timeout. A short prompt answered earlier (D-041), so the long prompt with 10 sentences is the suspect. 539 of 1,000 calls are used.
- **Decision:** for part 3 and any revision, MiniMax gets 5 sentences to a call; D-041's timeout and reply budget stay. DeepSeek keeps batch 10 and its 60 stored replies. The draws, their order, the prompt template and the inventory are unchanged. A `deviation-2.json` with the new code hash is written before the first new call; earlier MiniMax replies are history. Probe first, at most 3 calls: up to 2 on a batch-5 job; if both fail, 1 diagnostic call at batch 1, then stop blocked. Lane R313/A91 carries it out; the record and the PR name D-041 and D-042.
- **Why:** it changes only how many sentences share one call, not what is asked of each; batch 5 costs about 150 MiniMax calls for part 3 and about 210 for a revision (150 MiniMax, 60 DeepSeek), within the 461 left. A smaller draw would break the row; another provider would change the instrument.
- **Overturn:** the operator may overturn it (D-031).

## D-043 — Zones, and placement tested first: the loop manager's evaluation adopted (2026-12-06, planner, supervised round 16; delegated, D-031, on the loop manager's instruction)

- **Observed:** a read-only strong-model evaluation of the plan against D-039 (loop manager, 2026-12-06, private `output/eval_20261206-2/report.md`) found the plan sentence-classification first: the MV-09 inventory is sentence-level acts, moves barely track position (NMI 0.077), structure and placement have no rows, and D-040 item 2 ("a move is not a section heading") excludes the operator's own examples (background, problem statement; in fiction, the crime), which are paragraph and section roles. About 9 of 15 PRs that day were records or alignment.
- **Decision:**
  1. A **zone** level is added: the role of a paragraph or section ("why does this paragraph exist"), such as background or problem statement. D-040 item 2 is amended: a move is the role of a sentence and is not a section heading; a zone is the role of a paragraph or section and may coincide with one. Sentence moves stay.
  2. **PL-01 runs first:** own-paragraph recovery with a paragraph-position companion, no provider calls, criteria frozen in the row before the run.
  3. **MV-10 is re-scoped** to contiguous whole sections (about 40 sections from 30 or more held-out documents), reading sentence moves and a zone for each paragraph, zones consolidated to at most 6; kill: zone kappa under 0.40. The embedding-probe reading becomes secondary. Its design note follows PL-01.
  4. Then **SQ-01**, sequence regularity of moves and zones. (The id ST-01 is taken in `docs/todo-08-evaluation.md`.)
  5. Then a 10-minute operator page on one real report: moves, zones and the top 20 "fits better in paragraph X"; the loop manager checks it before the operator sees it.
  6. Alignment and record-only PRs are frozen: records fold into the work PR they belong to. AR-04 is folded into the next work PR that touches `docs/todo.md`.
- **Why:** PL-01 decides in minutes and without provider calls whether embeddings carry paragraph membership, the base of placement; an MV-10 on scattered sentences gives no sequences and its outcome changes nothing that is built next.
- **Overturn:** the operator may overturn it (D-031).

## D-044 — MV-10 ended instrument unsteady: the faults are in the instrument; a rerun is prepared, not yet run (2026-12-06, planner, supervised round 26, diagnosing round; delegated, D-031)

- **Observed:** the one MV-10 run (PR #963, record `docs/discovery/moves-zones-run-r313.md`) spent its 700 attempts in the main draw and ended "instrument unsteady": no verdict on moves or zones. The strong-model audit (D-023) found the record sound with caveats and two causes in the harness and the provider, not in the readers' judgment: the harness shows items as `[n]` and its parser refuses replies numbered `[n]:` (70 of 76 refused DeepSeek replies; without them DeepSeek leaves about 5 % of sentences unanswered, not 30 %), and MiniMax failed 334 of 483 attempts before a usable reply (two thirds of its first attempts on moves jobs). The development draw showed neither: 25 of 25 replies parsed.
- **Decision:**
  1. No figure of the run is read as a pass or a fail, and none feeds SQ-01 or OP-01. Kz 0.60 and Km 0.44 are described figures on the items both readers answered (222 of 266 paragraphs, 234 of 773 sentences).
  2. A rerun is intended, on fresh sections, under a new review-gated record (D-034). It is not started until row MV-13 has shown, with a counted probe of at most 40 MiniMax attempts on development sections, a call shape at which MiniMax answers reliably, and the display and parser agree under test.
  3. The rerun's harness sends the re-read before retries can use up the cap, and begins with a counted smoke step in which one real reply of each task must parse.
  4. If MiniMax cannot be made to answer, replacing a reader is not the planner's to decide (D-019): it becomes an owed item for the operator with the probe's evidence.
  5. SQ-01 and OP-01 wait for a steady instrument. PL-01's placement result does not depend on MV-10 and stands.
- **Why not rerun at once with a larger cap:** at the observed rates a larger cap buys failed attempts; the lesson of the run is that the development draw was too small to show either fault.
- **Overturn:** the operator may overturn any item (D-031).

## D-045 — One more counted MiniMax probe, with failure diagnostics, before the reader question goes to the operator (2026-12-07, planner, supervised round 28, diagnosing round; delegated, D-031)

- **Observed:** MV-13 (PR #964, note `docs/discovery/moves-zones-rerun-design-r313.md`) spent its 40 probe attempts: 25 answered, the best arm 6 of 8. Smaller calls, a doubled reply budget and one worker against four all left about one call in three failing, so D-044 item 2 is not met. The trial client drops the finish reason, the token counts and the provider's error code of a failed call, so neither failure kind could be diagnosed. The note also found that only 25 documents hold the 429 eligible sections left after MV-10's draws, below the confirmed record's 30-document floor.
- **Decision:**
  1. Row MV-14: the trial client keeps a whitelisted diagnostic of a failed call (kind, HTTP status, finish reason, token counts, provider error code; never a body, a message or a credential), and one second probe of at most 40 MiniMax attempts on development sections uses it.
  2. A call shape counts as answering reliably, for D-044 item 2, only if at least 15 of 16 attempts at that shape end in a parsed reply. The criterion is fixed here, before the probe.
  3. If MV-14 shows such a shape, the planner prepares the rerun's harness change and its new review-gated record (D-034). That record must restate the fresh-section rule with floors the remaining population can meet; lowering the 30-document floor or widening eligibility is decided there, under strong-model review, not here.
  4. If MV-14 shows none, no third probe is planned: the reader question becomes an owed item for the operator (D-019, D-044 item 4) with both probes' evidence.
  5. The display and parser fix (show `n.`, accept `[n]`) belongs to the rerun's harness change whatever the reader; it is not started before item 3 or the operator's answer under item 4.
- **Why one more probe and not the operator now:** the first probe could not tell a reply budget used up by reasoning from a provider-side refusal; each has a different cure, and one of them may cost nothing but a setting. Forty small calls are cheaper than a reader replacement with new anchoring.
- **Overturn:** the operator may overturn any item (D-031).

## D-046 — MV-16 read WEAK: sentence moves are not fed forward; SQ-01 runs on zones only (2026-12-07, planner, supervised round 36, diagnosing round; delegated, D-031)

- **Observed:** the one run under record `moves_zones_2` (PR #969, `docs/discovery/moves-zones-rerun-run-r313.md`) read **WEAK: moves do not hold on whole sections**. The instrument was steady this time (unanswered at most 8.7 %, re-read readable at both levels). Zones: Kz 0.515 [0.403, 0.621] on 267 paragraphs, neither killed nor only headings, under the 0.60 of a PASS. Sentence moves: Km 0.292 [0.240, 0.340] on 654 sentences, under the 0.40 kill; the EP-52, heading and document rivals predict the agreed moves as well as the readers agree; MiniMax agrees with its own second reading at 0.45 [0.36, 0.51]. The strong-model audit (D-023) recomputed the reading with 0 mismatches and found no material fault. LLM-built labels; no expert judged anything; one draw of 40 sections.
- **Decision:**
  1. The record's kill is applied as written: sentence moves are reported as not steady in context. No move label or move sequence of this run feeds SQ-01 or OP-01.
  2. Zones are neither dropped nor cleared by the record (it says a PASS would feed SQ-01 and OP-01 and is silent on WEAK). SQ-01 (the row in `docs/todo-09-corpus.md`; D-043 item 4 is amended) is re-scoped to **zones only**, on the run's hand-off `sequences.jsonl`, with no provider call, each reader's sequences read separately, its criteria frozen in the row before the run. Its reading is labelled "on WEAK LLM-built zones, 40 sections, one draw" and decides nothing beyond that draw.
  3. OP-01 waits for SQ-01. It shows zones and placement (PL-01) only; sentence moves stay off it until the operator has taken up item 4 (D-043 item 5 is amended).
  4. The planner plans no further move-reading run. Two causes are not separated: whole-section context, and MiniMax read with thinking off (the MV-09 reference, Km 0.652, was read with thinking on, and MV-13 found no thinking-on shape that answers reliably). Separating them needs a different reader or new reader settings and a new record on the sections left, which is the operator's to decide (D-019, D-044 item 4). It is opened as an owed item (dashboard item `D-046-moves-reader`, and a line under row MV-16) with the recommendation to stay at zones and placement until SQ-01 and OP-01 are read.
- **Why not stop at the kill:** the zone level is the level D-043 added for structure, it passed its own kill, and SQ-01 on it costs no call and reads in minutes; the alternative is to wait on the operator with nothing running.
- **Overturn:** the operator may overturn any item (D-031).

## D-047 — OP-01's first page failed the audit: eligibility filter, report rule on eligible paragraphs, and a word budget in place of "top 20" (2026-12-07, planner, supervised round 41, diagnosing round; delegated, D-031)

- **Observed:** the first OP-01 build (R313/A108, PR #971, head 8fde3de) did not pass the strong-model audit (D-023; LLM-built audit, no expert or operator judgment; PR comment issuecomment-7471903415). The builder and its key were sound. Of 29 zoned paragraphs of the report chosen by D-046's rule, 5 were continuous prose, 14 debris or cut and 10 list items; 9 of 25 placement items were defective; the page ran to 8,888 displayed words over 54 marks, about 45 minutes. "Most zoned paragraphs" rewards fragmented sections. The debris comes from the conversion and the paragraph membership, which treat every blank-line block as a paragraph, not from the builder. No candidate report fits 20 suggestions and 5 controls into 10 minutes: the top 20 alone cost 3,300 to 5,700 words in every candidate.
- **Decision:**
  1. A mechanical **eligibility filter** on paragraphs (40 or more words; starts with an uppercase letter or opening quote; ends in sentence punctuation; no URL; at most 15 % of tokens with a digit; no list marker; the preceding non-footnote paragraph also ends in sentence punctuation) is applied by code at the freeze, to the zoned paragraphs before the report rule and to the placement population. Shown placement sentences must be whole (found in the home paragraph, uppercase or quote start, sentence punctuation, 8 or more words, no URL).
  2. The **report rule** becomes: among the two-section documents of MV-16's hand-off, the most eligible zoned paragraphs; ties to the smallest key. One fallback to the next document by the same rule if the executor's read finds more than 2 defective shown units; no third choice.
  3. **Length is a word budget** (D-043 item 5 and D-046 item 3 are amended): the first 8 eligible zoned paragraphs of 150 words or fewer, gaps collapsed to a count, zone definitions shown once; the 5 strongest suggestions and 2 blind controls, both paragraphs 150 words or fewer, never truncated; at most 2,600 displayed words; the page says "10 to 12 minutes" and says how many paragraphs and sentences the filter left out.
  4. The thresholds were set by the auditor after reading the first report only; the other 14 candidates were evaluated by code, in counts. This is stated on the record as a limit: the filter was not fixed blind to the first report.
  5. The durable repair, a paragraph membership that types blocks (body, footnote, list item, fragment) and stitches body blocks across footnote runs, is new work (row MV-17 to be opened by the planner); it changes paragraph identity, so MV-16's zones do not map onto it. Described, post hoc and not a re-reading of MV-16: 123 of its 267 zoned paragraphs fail the filter, and raw reader agreement is 99 of 144 on passing against 60 of 123 on failing paragraphs.
- **Why not a new rule-free pick by hand:** a report chosen after reading is the planner's taste, not a draw; a filter and a rule fixed before the next text is read can be audited and reused.
- **Overturn:** the operator may overturn any item (D-031).
- **Rule 6 made exact (2026-12-07, planner, supervised round 42; delegated, D-031):** the 2,600-word budget counts a text shown twice once: an item's sentence standing above its home paragraph is counted in the paragraph only. Fixed after the first build under these rules reported 2,647 words (2,480 on this basis); no shown content changed.
- **Audit 2 amendments (2026-12-07, planner, supervised round 44; delegated, D-031):** the second build (root-4) was audited "not yet" (LLM-built audit, no expert or operator judgment): all 15 shown units were real prose, but the display function deleted Greek letters, operators and exponents from math spans, so 2 units read as wrong. Decided: inside a closed math span no symbol is deleted (Greek letters and common operators as Unicode, exponents kept visible, an unknown command shown by its name); the page says "about 15 minutes" in place of "10 to 12" (item 3 is amended: 2,480 words of dense prose and 15 decisions do not fit 12 minutes; the content is not cut again); the top screen states that the rule and thresholds were set after an earlier page failed and that the rule picks the cleanest candidate, gives the filter counts with their denominators, writes chance as a percentage, names each interval's level and says what the placement items are (the strongest of the suggestions found). Rebuilt from the same freeze; no new freeze. Not changed, recorded as residuals: "neither of these" cannot name another zone except in the free-text box; internal abbreviations on the top screen; no leave-page guard.
- **Rule 6 amended (2026-12-07, planner, supervised round 44; delegated, D-031):** the word budget is 2,800 on the same count basis. 2,600 was sized for "10 to 12 minutes"; the page now says "about 15 minutes", and the 141 words added are the top screen's statements of its own limits. Raised after the third build attempt reported 2,617 words (2,784 with repeats); no shown unit changed.

## D-048 — Two tests without LLM labels beside the OP-01 page: bottom-up clusters (BU-01) and zone order within one kind (SQ-02) (2026-12-07, loop manager's ruling, recorded by the planner in supervised round 42, a diagnosing round; delegated, D-031)

- **Observed:** the tests since D-043 start from a category list that LLM readers apply (zones Kz 0.515, WEAK; sentence moves Km 0.292, not fed forward, D-046), and SQ-01 pooled seven kinds of document and showed no zone order. The operator's own idea was the other way round: converge from how sentence types cluster in documents. The loop manager ruled on 2026-12-07 to add two cheap tests without LLM labels, beside the OP-01 page and not in its place. The ruling stood only as a dashboard news line for two rounds, so no round could plan it; the supervisor's no-advance breaker found that.
- **Decision:**
  1. **BU-01:** cluster the stored vectors with local topic removed, at sentence and paragraph level, fitted on half the documents and read on the other half against four position targets, each against shuffles that hold topic fixed and against a length rival. Criteria frozen in the row before any run (PR #972).
  2. **SQ-02:** SQ-01's test inside each kind of document with enough sections (3 of 7 areas), with a power figure, so that a small kind reads "cannot tell at this size". Criteria frozen in the row before any run (PR #972).
  3. Neither makes a provider call, and neither reads a cluster or a zone by eye: whether clusters read as roles is a later, audited step.
  4. The thresholds (the 0.01 floor, k = 8, power 0.5, the floors of 5 documents and 7 sections) are the planner's, set before any run, the kind floors with the counts known.
- **Overturn:** the operator may drop or change either test (D-031).

## D-049 — The planner's reading of BU-01 and SQ-02: no structure is shown, on the zone list or in bottom-up clusters; the next work is placement, measured by planted misplacements (2026-12-07, planner, supervised round 46; delegated, D-031)

- **Observed:** three tests of structure have read, none with expert judgment. Top-down, on LLM-built zones (Kz 0.515, WEAK; MV-16): SQ-01 pooled, "no zone order shown"; SQ-02 within one kind, engineering "no zone order shown" (weak, power 0.67 and 0.71), social science and computing "cannot tell at this size". Bottom-up, with no category list (BU-01): "no line-up shown on any target"; the only signal, sentence first/interior/last (T1), beats the length rival but sits under the 0.01 floor (0.0064), and paragraph position by document third (P2) appears only when local topic is not removed, so it may be drift of topic. Against these, PL-01 read "placement signal": a sentence's own paragraph beats its neighbours at 67.3 % against a chance of 33 %, 5.2 points over TF-IDF. MV-17 showed that typing blocks does not clean the paragraphs (D-047's filter stays).
- **Reading:**
  1. On this corpus and these instruments, the zone list carries no measured order, and the embeddings organise by position only faintly on their own (sentence first/interior/last, 0.0064, under the floor). Neither says no structure exists: the zones are weak, the kinds are small, and 65 documents of seven kinds are a mixed corpus. It says structure is not the next thing that can be measured here.
  2. The zone list is kept as it stands, only as a descriptive layer on the OP-01 page with its WEAK label; no new zone run, zone-order test or new list is planned. Whether clusters read as roles (D-048 item 3) is not taken up, since they do not line up with position.
  3. Placement is the one signal that held, and it is D-039's third step. Its open question is whether the signal finds a sentence that is out of place, not only recover one that is in place. Row PL-02 measures that without labels: sentences moved by code into a neighbouring paragraph, then searched for. A planted move is easier than a real misplacement and the source text is assumed well placed; both are limits of the row.
  4. What follows OP-01: the page waits for the loop manager and then the operator; nothing is built on it before its marks. If the operator's marks on the 5 placement items and the 2 controls disagree with PL-02's reading, the marks win, and placement is read again.
- **Overturn:** the operator may overturn any item (D-031); D-046 item 4 (another reader for sentence moves) stays owed and is not affected.

## D-050 — Editor pause lifted; the analysis layer stays the priority (2026-12-07, operator)

- **Ruling:** "Pause lifted. but epistemics needs to still be a priority." The D-027 editor pause
  is lifted; D-027 otherwise stands as D-039 left it.
- **Whose words:** only the quoted sentence is the operator's own. The terms below (what the thin
  demo shows, one editor lane, the order) are the loop's reading of the ruling, as the loop manager
  recorded it (D-031).
- **Terms:** the loop may resume editor work, starting with the thin demo: one real report in the
  editor with placement suggestions shown in the margin, from precomputed results. Zone tints may
  be shown beside them only as what the records support (D-046, D-049): LLM-built labels that
  read WEAK, a description of single paragraphs, with no claim about order or structure and
  nothing built on them.
- **Priority unchanged:** the analysis layer stays first: the epistemic dimensions and the D-039
  focus on moves, structure and placement. Editor work runs **alongside, never instead**:
  - at most **one editor lane at a time**;
  - an analysis lane always takes precedence for Codex/Claude capacity;
  - no editor task may block or delay an analysis task;
  - nothing the editor shows may claim more than the analysis records support (D-023).
- **Order:** PL-08 (placement re-read) finishes first; then the thin demo starts as the one editor
  lane.
- **Unchanged:** D-039 (primary focus), D-031 (decide as recommended), D-023 (quality bar), the
  grounds flag kept for later.
- **Overturn:** the operator may overturn any term (D-031).

## D-051 — "Embeddings cannot carry role" is not shown: one zone probe with enough labels (ZP-01), one test of the epistemic profile on plants (PL-13); placement reads stop (2026-12-07, loop manager's ruling, recorded by the planner in supervised round 25, a diagnosing round; delegated, D-031)

- **Observed:** a read-only strong-model evaluation of the work since D-039 (Fable, 2026-12-07, private `output/eval_20261207/report.md`; LLM-built, no expert or operator judgment) was adopted by the loop manager on 2026-12-07 (dashboard news, 20:28Z) under D-031. Until this entry the ruling stood only as a news line. What the evaluation rests on, each as the tracked records carry it:
  - Placement: a sentence's own paragraph beats its neighbours 5.2 points over TF-IDF (PL-01), and machine-planted sentences are found at a sentence AUC of 0.74 (centroid-matched plants, PL-06) to 0.92 (far plants, PL-05). The reads of real candidates are weak and sit at paragraph edges: every hit of PL-10 is one or two paragraphs away, most hits of PL-11 are at distance 1, and PL-12 read "not shown inside paragraphs at this size" (LLM-built stand-in reads, with their audits' limits).
  - Zones: MV-16's embedding probe read "probe does not recover" (held-out kappa 0.06 [−0.02, 0.14]), but it was trained on 159 agreed paragraphs over 7 labels (6 zones and "other"). The same stored vectors, with 1,001 to 1,603 agreed labels per dimension, give AUC 0.877 to 0.976 on the four epistemic dimensions (EP-52; LLM-built labels; two-class AUCs on sentences, not like for like with a 7-label kappa on paragraphs).
  - BU-01, SQ-01 and SQ-02 tested position and order, not role: position predicts the agreed zones at kappa −0.03 [−0.09, 0.05] (MV-16's rival table), and SQ-02's power was 0.05 to 0.71.
  - The target itself is of middling steadiness: Kz 0.515 over all 267 paragraphs, 0.577 on the 163 paragraphs of 2 or more frame sentences; raw reader agreement 99 of 144 on paragraphs that pass D-047's filter against 60 of 123 on those that fail (D-047 item 5, post hoc).
- **Reading (the evaluation's, adopted):** the likeliest causes, in order: too few labels for the probe; noisy units (short and broken paragraphs); a corpus too small to show order. "Embeddings cannot carry role" has not been shown, because role was never tested with enough supervision.
- **Decision:**
  1. **ZP-01**, a zone probe with enough labels. The two D-019 trial readers label about 2,500 eligible paragraphs (3 or more sentences, D-047's filter) with MV-16's zone list unchanged; only labels both readers agree on are used; the criteria are fixed in a review-gated record before any call (D-034). Five arms: (A) a baseline of position, heading, length and kind of document; (B) the mean of the paragraph's centred sentence vectors; (C) the paragraph embedded whole; (D) B with the paragraph's epistemic profile; (E) discourse connectives. With a learning curve, and engineering read beside the rest.
  2. **ZP-01's thresholds** are the evaluation's, adopted by the loop manager, set before any label exists. **Pass:** the best embedding arm reaches kappa 0.40 or more and is at least 0.10 above arm A, in both halves of a split by document. **Kill:** with 1,500 or more labels, the best embedding arm is under 0.25 or is not beyond arm A. **Early stop:** reader agreement on eligible paragraphs under 0.50. What the evaluation leaves open (how the halves are dealt, how the best arm is chosen, that bars are read on point estimates, that the 1,500 are agreed labels in all and that the kill needs both halves, what "not beyond" means, which agreement figure, when the early stop is read) is fixed by the planner in row ZP-01 and its record, each named as the planner's.
  3. **PL-13**, the epistemic profile on plants, with no provider call: on PL-06's centroid-matched plants, does a misfit of the sentence's epistemic profile against its paragraph add AUC to the centred misfit (W, 0.7363 [0.7220, 0.7568])? Its bars are the planner's, frozen in the row before any run. Arm D of ZP-01 is the other half of the epistemic question.
  4. **Placement reads stop.** No further stand-in read of placement candidates is planned. PL-08 to PL-12 stand as they are: LLM-built stand-in reads, each with its audit's limits, outranked by the operator's marks on OP-01 (D-049 item 4, unchanged). PL-13 is not a read: it makes no call and shows no sentence to a reader.
  5. **Order.** ZP-01 first; PL-13 beside it. **If ZP-01 passes:** a zone-order test on predicted zones, sized for a power of 0.8 or more, and placement by role; each gets its own row with criteria frozen first. **If ZP-01 is killed:** one test of an encoder that sees the neighbouring sentences, and after that the choice between roles read by an LLM and a new corpus is the operator's (D-031: the reference corpus is the operator's to change). **If neither** (this branch is the planner's, not the evaluation's): "cannot tell at this size", and the planner decides with the learning curve whether more labels are worth their calls; more labels would need a new record on fresh paragraphs (D-034).
  6. **Amended:** D-049 item 2 ("no new zone run, zone-order test or new list is planned") is lifted for ZP-01 and for the zone-order test of item 5; the zone list itself is still not changed. D-043 item 3 ("the embedding-probe reading becomes secondary") does not bind ZP-01, where the probe is the reading. The last sentence of D-049 reading 1 ("structure is not the next thing that can be measured here") does not bind ZP-01. ZP-01 spends most of the sections not yet read, which D-046 item 4 keeps for a possible new reader of sentence moves; zone labels on a section do not bar a later move reading of it, but such a reading could no longer be on unread sections. D-046 and D-049 otherwise stand: MV-16's zones stay WEAK and nothing is built on them.
- **Whose this is:** an LLM-built evaluation by one strong model, read-only, adopted by the loop manager under D-031 and recorded by the planner. No expert and no operator judged anything in it. A pass of ZP-01 would say that the stored vectors predict labels two LLM readers agree on, not that an expert would give those labels.
- **Why not go on reading placement candidates:** the showable pool is used up (PL-12's audit, limit 4) and PL-10 and PL-12 read not shown and PL-11 a weak pass with most hits at distance 1; none separates a misplaced sentence from a paragraph boundary one sentence over. **Why not stop at the zone probe's 0.06:** 159 labels over 7 classes is a test of the label count, not of the vectors.
- **Unchanged:** D-019 (the readers; replacing one is the operator's), D-023, D-029 (the dimensions are used as they are, as features; nothing is retuned), D-031, D-034, D-039 (primary focus; the epistemic dimensions as features of moves), D-047's filter, D-050 (one editor lane, analysis first).
- **Overturn:** the operator may overturn any item (D-031).

## D-052 — ZP-01 read "cannot tell at this size", one or two paragraphs from the kill; no more labels; one test of an encoder that sees the neighbouring sentences (ZP-02) (2026-12-08, planner, supervised round 4 of the restarted count, a diagnosing round; delegated, D-031; the loop manager's concurrence is owed)

- **Observed:** ZP-01's one `read` under the confirmed record `zone_probe` (R313/A135, PR #1032; LLM-built labels, agreed by two readers; no expert judgment; one draw; confirmed by the D-023 strong-model audit, 289 figures recomputed, 0 mismatches). 1,622 agreed labels. Best embedding arm D (sentence means with the epistemic profile) in both directions: 0.2670 [0.2086, 0.3065] and 0.2481 [0.1711, 0.3145] against the pass bar 0.40 and the kill bar 0.25; D minus the baseline A +0.1321 [0.0551, 0.1956] and +0.1165 [0.0309, 0.1919]. No pass; one half killed, by 0.0019. In the other direction D was chosen over arm C by 0.0012 in selection (320 against 318 correct of 844), and with C chosen that half would be killed too. Arm B, MV-16's arm, is under 0.25 in both halves (0.2367, 0.2359). The learning curve is flat: D reads 0.2410 and 0.2409 trained on 125 labels, 0.2670 and 0.2481 on all (844; 778). The four-feature epistemic profile alone reads 0.2816 and 0.2031. Reader agreement Kz 0.5836; a third of the accepted replies carry more lines than asked, and Kz is 0.6793 where both replies are exact against 0.4565 elsewhere (the audit's finding; confounded with the make-up of sections).
- **Reading (the planner's):** the record's rule gives "cannot tell at this size" and that is the reading. Beside it: the vectors carry something of the agreed zones beyond position, heading, length and kind (about +0.12 kappa, intervals clear of 0 in both halves), and nothing near the 0.40 that zone order or placement by role would need. D-051's first cause, too few labels, is not what the curve shows: with 125 training labels D already reads 0.2410 and 0.2409 against MV-16's 0.06 on 159, and 0.2670 and 0.2481 on all (the audit's own addition, not in `results.json`, gives arm B 0.2241 and 0.2229 at 125). The rise over MV-16 is therefore not shown to come from the label count; it comes with a different arm set and the cleaner population (D-047's filter, 3 or more sentences), which this record cannot separate. "Embeddings cannot carry role" is still not shown; "these stored vectors, read by a linear probe, recover the agreed zones" is not shown either, and the nearer other reading is the kill.
- **Decision:**
  1. **No more labels** (D-051 item 5, the planner's branch). The curve gives no reason to expect a pass from two or four times the calls, and a new record on fresh paragraphs would spend most of what is left unread.
  2. **ZP-01 is done** with the reading above. MV-16's zones stay WEAK and nothing is built on them (D-046, D-049 unchanged); the zone-order test and placement by role of D-051 item 5 are not opened.
  3. **ZP-02**, the one test D-051 item 5 names for the kill, is run now, since the reading sits at the kill's edge and the test needs no call and no new label: on ZP-01's agreed labels and halves, sentence vectors pooled from the encoder's token states with the section in view against the same pooling of the sentence alone. Its bars are the planner's, frozen in the row and in a review-gated record before the run (D-034). This extends the "neither" branch of D-051 item 5, which gives the planner only the question of more labels: the kill branch's one test is borrowed because the reading sits at the kill's edge, and it commits the operator to nothing. Arm C of ZP-01 is not that test: it read lower than B, but it changed the unit and the pooling together.
  4. **After ZP-02**, unless it reads a pass, the choice between roles read by an LLM and a new corpus goes to the operator as D-051 item 5 says, with ZP-01's and ZP-02's figures and the planner's recommendation. No dashboard item is opened before that. If ZP-02 reads a pass, the pass branch of D-051 item 5 opens instead (a zone-order test sized for a power of 0.8 or more, and placement by role), each its own row with criteria frozen first.
  5. **Carried to that choice, deciding nothing now:** the epistemic profile alone does about as well as 1,024 dimensions on one half, and A with the profile reads 0.3098 and 0.2178; reply form bounds what any probe can reach on these labels.
- **Whose this is:** the planner's, on an LLM-built reading audited by one strong model. No expert and no operator judged anything in it.
- **Unchanged:** D-019, D-023, D-031, D-034, D-039, D-046, D-047, D-049, D-050, D-051 items 1 to 4 and 6.
- **Overturn:** the operator or the loop manager may overturn any item (D-031).

## D-053 — ZP-02 read "context adds nothing to the probe"; the choice between roles read by an LLM and a new corpus is raised to the operator, with the planner's recommendation (2026-12-08, planner, supervised round 22, a diagnosing round; delegated, D-031; the loop manager's concurrence is owed)

- **Observed:** ZP-02's one completed `read` under the record `zone_context` (R313/A142, PR #1052; LLM-built labels, agreed by two readers; no expert judgment; one draw; test halves already read by ZP-01; confirmed by the D-023 strong-model audit, 211 figures recomputed, 0 mismatches). On ZP-01's 1,622 agreed labels and halves: S0 (the sentence alone) 0.2225 and 0.2044, S1 (the section in view) 0.1654 and 0.1255; S1 minus S0 −0.0571 [−0.1281, 0.0087] and −0.0789 [−0.1485, −0.0133]; killed in both halves; the pass is met in neither. The audit's limits: after document centring 95 % of S1's variance lies between sections, so the test reads section-dominated vectors; the sign of S1 minus S0 depends on the probe's penalty, the kill does not.
- **Reading (the planner's):** the record's rule gives "context adds nothing to the probe" and that is the reading. With MV-16 (0.06 on 159 labels) and ZP-01 (0.2670 and 0.2481 against 0.40, a flat learning curve), three tests have not shown that the stored vectors, or this context variant of them, recover the agreed zones well enough to build zone order or placement by role on. What stays shown: about +0.12 kappa over position, heading, length and kind (ZP-01). "No encoder with context could" is not shown: one model, one context rule, one probe.
- **Decision:**
  1. **ZP-02 is done.** No further variant of it (another pooling, a section-centred S1, another penalty) is run by the loop: each would be a fresh look at test halves now read by ZP-01's five arms and by S0 and S1, and in the audit's penalty sweep no variant reaches 0.05 (the closest, at L2 1.0, is +0.044, a point estimate).
  2. **The choice goes to the operator** as D-051 item 5 and D-052 item 4 say: roles read by an LLM, or a new corpus. Raised as dashboard item `D-052-item-4-choice` with the brief page `choice-zp02-r313` on the review server (D-021; private under `output/`, figures only), which also offers "neither".
  3. **The planner's recommendation: roles read by an LLM, on the present corpus.** First one test of zone order and of placement by role on the 1,622 stored agreed labels (no new call), criteria frozen first (D-034); only if that passes, a check that a local model can read the zones (the product runs offline on local models). A new corpus is not recommended now: the learning curve is flat and nothing points to the documents as the cause; more documents of one kind would serve the order tests' power, which matters only once zones have shown a use.
  4. **Until the answer, no zone work starts** (no row is opened for item 3's test; MV-16's zones stay WEAK, D-046 and D-049 unchanged). The loop does not wait: the one editor lane goes on (D-050, DE-16).
- **Whose this is:** the planner's, on LLM-built readings audited by one strong model. No expert and no operator judged anything in it. The choice itself is the operator's and is not made here.
- **Unchanged:** D-019, D-023, D-031, D-034, D-039, D-046, D-047, D-049, D-050, D-051, D-052.

## D-054 — Option A's first test runs now, on the stored labels, before the operator's answer (2026-12-08, the loop manager's ruling under D-031, recorded by the planner in supervised round 24, a diagnosing round)

- **Ruling (the loop manager's, as given to the planner):** with only the editor lane running (DE-17) and the analysis idle while the operator considers the brief on roles or a new corpus, D-050 is not met in spirit: the analysis layer is the priority. Option A's first test needs no provider call (the 1,622 agreed labels are stored) and does not pre-empt option B. It starts now as the analysis lane: zone order within a kind, with its power stated first, and placement by role on topic-matched plants (does a sentence's own zone against its paragraph's zone add to the centred misfit). It is framed as "option A, first test, no new calls" and is reversible if the operator picks B.
- **What changes:** D-053 item 4 ("until the answer, no zone work starts") is amended for this one test, row ZP-03 of `docs/todo-09-corpus.md`. Everything else of D-053 stands: the choice is the operator's and is not made here; no call is spent; no further zone work follows from ZP-03 before the answer, whatever it reads. D-049 item 2 ("no new zone run, zone-order test or new list is planned") is lifted for ZP-03 only, as D-051 item 6 lifted it for ZP-01. D-052 item 2 stands: ZP-03 is D-053 item 3's test on agreed labels, not D-051 item 5's test on predicted zones, and the 0.8 is borrowed from that item as a bar, the test not being sized for it. ZP-03 defines no pass of D-053 item 3.
- **The planner's choices in the row (D-031), each set before any figure of the test exists:** the order test is SQ-02's procedure on the agreed labels, read per kind, with a power of 0.8 as the size D-051 item 5 asks for and "cannot tell at this size" under it; the power is computed and written by its own command before the reading can be formed. The placement test is stated as a ceiling: the stored labels are per paragraph, so a sentence is given the agreed zone of the paragraph it was written in, which makes the zone difference an oracle wherever a plant crosses zones. A kill there ("even at the ceiling, role adds nothing") would count against option A's use for placement; any other reading shows room only and is not specific to role (any labelling that differs between the two paragraphs gives it; a permuted labelling is shown beside). A version without the ceiling (the sentence's zone read by ZP-01's probe) is shown beside and decides nothing.
- **Reversible:** the test writes one private result folder and one record; it changes no label, record or product code. If the operator chooses a new corpus or neither, the result is kept as evidence and nothing is built on it.
- **Whose this is:** the ruling is the loop manager's; the row's bars and framing are the planner's. No expert and no operator judged anything in it. The operator's own words are not quoted here.
- **Unchanged:** D-019, D-023, D-031, D-034, D-039, D-046, D-047, D-049 but item 2 as above, D-050, D-051, D-052, D-053 items 1 to 3.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's choices (D-031).

## D-055 — ZP-04 characterises ZP-03's zone order before the operator's answer (2026-12-08, the loop manager's ruling under D-031, recorded by the planner in supervised round 27)

- **Ruling (the loop manager's, as given to the planner):** round 27 started only an editor lane (DE-18); analysis must run alongside (D-050). The next analysis step from ZP-03 is to confirm and characterise its zone order with no new calls: which kinds, what pattern, how strong, held out by document, power stated; and a draft of how an out-of-order zone flag would read in the editor. Decide as recommended (D-031).
- **What changes:** D-053 item 4 (as D-054 amends it) and D-049 item 2 are amended for this one descriptive step, row ZP-04 of `docs/todo-09-corpus.md`. No call is spent, no label made, nothing built into the editor, no pass of D-053 item 3; the operator's choice (`D-052-item-4-choice`) is not made here.
- **The planner's choices in the row (D-031):** the two kinds ZP-03 read regular; forward share and tau against the canonical order, merged runs to separate order from persistence; power before the reading; set with ZP-03's figures in view, which the row states.
- **Reversible:** one private result folder and one record; no product code.
- **Unchanged:** everything D-054 leaves unchanged, and D-054 itself.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's choices (D-031).

## D-056 — An analysis lane runs in every round; option A goes on as recommended (2026-12-08, the loop manager's ruling under D-031, recorded by the planner in supervised round 32, a diagnosing round)

- **Ruling (the loop manager's, as given to the planner):** the rounds since ZP-04 finished (supervised round 29, 15:57 UTC) started only editor lanes (ED-05, AP-11; DE-18 before them) and the analysis has been idle since; that breaks D-050, under which the analysis layer is the priority and analysis lanes take precedence. Option A (roles read by an LLM) is decided as recommended (the loop manager, D-031, dashboard news of 2026-12-08 16:41 UTC), reversible if the operator picks B. An analysis lane starts now beside the editor lane, and one runs in every round unless the analysis is truly blocked, as the rule below says.
- **Planner rule:** a round does not end with no analysis lane running unless the analysis is truly blocked; if it is, the round's news says why. Written into `AGENTS.md` (Unattended rounds).
- **What changes:** D-053 item 4 ("until the answer, no zone work starts") no longer holds the loop: zone work under option A proceeds, each test with its criteria frozen first (D-034) and audited (D-023). D-049 item 2 is lifted for option A's tests. D-054's "no further zone work follows from ZP-03 before the answer", the same line in ZP-03's note, and D-055's one-step limit are superseded for option A's tests. The operator's own answer (`D-052-item-4-choice`) stays open on the dashboard and overrides this when it comes.
- **First lane under it:** row ZP-05 of `docs/todo-09-corpus.md` (the out-of-order flag on machine-moved paragraphs, held out by document, no provider call), the planner's choice between the loop manager's two examples: the other, a local GPU model reading the zones, could not start because no GPU could be checked from this host and no local model is served (D-019); it is the next analysis row once a card can be checked.
- **Whose this is:** the ruling and the rule are the loop manager's; the choice of ZP-05 and its bars are the planner's. No expert and no operator judged anything in it.
- **Unchanged:** D-019, D-023, D-031, D-034, D-039, D-046, D-047, D-050, D-051, D-052; D-054 and D-055 but for the lines named above.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's choices (D-031).

## D-057 — ZP-05's first run is void for a module error; one corrected run is allowed, checked against the audit's own figures (2026-12-08, planner, supervised round 34, a diagnosing round; delegated, D-031; the loop manager's concurrence is owed)

- **Observed:** ZP-05's lane (A156, PR #1075, head d2857c0) ran `power` and `read` once each. The independent review read ready-with-minors (PR comment 7525919137). The D-023 strong-model audit, which wrote its own implementation from the row's text before reading the lane's module, read **not yet: 1 material, 2 minor**. The material finding: the module puts a document's sections in order by `min(secs[key]['sentences'])`, the smallest sentence-id string, and the ids are hash-like, not positional; the lane's order equals text order in 4 of the 20 documents. The row pins the plant draw and the power draws to "a document's sections in text order", so each draw went to another section and every figure of the first run differs from the one the row determines. With only the order key switched to the lane's, the audit's code reproduces the lane's figures exactly (tolerance 1e-9), so the order is the sole cause. The lane's tests missed it because their synthetic sections carry numeric positions.
- **What the audit's recomputation shows (LLM-built labels, no expert judgment; the audit's figures, not yet the row's result):** both reading sentences stand (engineering "finds weakly; the interval includes 0.60", social-science "finds", its lower end thinner); engineering's independent-zones rate is 0.050 instead of 0.080, so its caveat falls away, though the two rates are within the noise of 200 sets.
- **Ruling:**
  1. The first run is void as the row's result: an implementation error, not a criterion. No criterion of ZP-05 changes. Its files stay in `output/moves/zp05-r313/` untouched, as the superseded run.
  2. The row has its commands each refuse a second run, and the lane's packet said no command is run twice, so that no one chooses among runs. Here nothing can be chosen: the corrected figures are determined by the row and its seeds, and the audit computed them independently before any fix existed (its figure file's sha256 fb70508e…17b20cb2b, kept in the round's records). One corrected run of `power` then `read` is therefore allowed, into `output/moves/zp05-r313/corrected/`. The refusal still holds in each folder: `power` and `read` write once into `corrected/` and the first folder is not written again. There is no third run.
  3. The repair is bounded: the order key (the section's index in its document, checked against the section's smallest paragraph number; the run stops if the two disagree in any document), a test with ids that do not sort in text order, the docstring naming that the permuted figure uses sections of 2 or more (a reading of the row's "all agreed paragraphs"; the module and audit 1 both permute within the sections of 2 or more, so the figure stays comparable; it decides nothing), and the record rewritten on the corrected figures with the first run named as superseded and why. The record's line "most of each main figure is not from broken runs alone" is reworded to what the figures support.
  4. A second strong-model audit compares the corrected `results.json` and `power.json` with the first audit's own figures (tolerance 1e-9) and re-reads the record. The readings are reported only after it reads "passes D-023".
- **For later packets:** a test of an order must use ids that do not sort in the wanted order; the planner names this in every packet that pins a draw to an order.
- **Whose this is:** the planner's ruling under D-031. The audit is LLM-built; no expert and no operator judged anything in it.
- **Unchanged:** D-023, D-034, D-056 and ZP-05's row.
- **Overturn:** the operator or the loop manager may overturn any item (D-031).

## D-058 — The next analysis row is a local GPU reader of the zones; no further null variant of the flag (2026-12-09, the loop manager's ruling under D-031, recorded by the planner in supervised round 57, a diagnosing round)

- **Ruling (the loop manager's, as given to the planner):** the zone flag has five robustness reads (ZP-08 to ZP-12), each about "3 of 6 kinds"; more null variants will not change the direction. The open question the roles brief named is still untested: can a local GPU model (D-019; the product runs offline) read the zones as well as the two cloud readers? The next analysis row, frozen: the local model against the 1,622 agreed labels, kappa against each reader and against their agreement; GPU only; skip if the GPU is busy; cloud fallback per D-019 for the comparison (the planner reads this as: the cloud readers are the comparison side; their stored ZP-01 labels serve, so no new cloud call is made). If it cannot, option A needs a cloud call per paragraph, which is a product decision for the operator.
- **What the planner had planned and sets aside:** a row testing the flag on a paragraph inserted from another section of the same document, against document-shuffled zones (drafted in this round, never merged, no figure computed). It is not a null variant of the same test, but it is one more read of the flag, and the ruling puts the reader first. It may return after ZP-13.
- **Observed from this host (2026-12-09, planner's probes, read-only):** `nvidia-smi` fails ("Failed to initialize NVML: Unknown Error") although `/proc/driver/nvidia/gpus` lists five cards, so no card can be checked free, as D-019 requires before loading anything; no model server runs on loopback and no inference runtime is installed; the gateway `192.168.0.94:9292` answers 401 without a key, and `.env` holds only the two cloud keys. So the row's calls cannot start today: the harness, its tests and `preflight` can.
- **What follows:** row ZP-13 of `docs/todo-09-corpus.md` (criteria frozen, D-034); its lane (R313/A180) builds `experiments/zone_reader_local.py` and its tests and runs `preflight`; `label` waits for access. The comparison side is ZP-01's stored cloud labels, so no cloud call is made and D-019's cloud exception is not used. The owed item `local-reader-access` asks the operator for one of: the gateway key in `.env` as `LOCAL_LLM_API_KEY` with the alias this project may request, or a card named free with NVML working in this container. The item says that the 2,500 paragraphs with their section context will be sent to that endpoint; the operator's answer is the opt-in of invariant I9 for this run, and D-019 option B's strong-model review applies to the module's PR. The roles brief is the page `choice-zp02-r313`.
- **D-056:** an analysis lane runs (the harness). If it finishes before access comes, the analysis is blocked on `local-reader-access` and the round's news says so.
- **Whose this is:** the ruling is the loop manager's; the row's bars, the margin of 0.10 and the endpoint rule are the planner's. No expert and no operator judged anything in it.
- **Unchanged:** D-019, D-023, D-031, D-034, D-039, D-050, D-056.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's choices (D-031).

## D-059 — Strategic round: the flag is tested on real paragraphs next, with cloud readers; the grounds flag stays parked; no more reads of "3 of 6 kinds" (2026-12-09, planner, strategic round on the strong model, D-014; on the loop manager's instruction under D-031; the loop manager's concurrence is owed)

- **Observed on main (eeee2a5):** no gate reads `passed`. Phase 0 is open; D-040's MV-10 ended instrument unsteady and its sentence moves read WEAK (D-046). What works in part: paragraph zones read by two cloud models (1,622 agreed labels, Kz 0.58) and an out-of-order flag above every null in 3 of 6 kinds (ZP-05 to ZP-12), all on machine-moved paragraphs, LLM-built, no expert judgment. The demo draws that flag on one real report (89 paragraphs placed, 9 flagged, as the DE-19 lane reported). Blocked on the operator: `local-reader-access` (ZP-13), `D-052-item-4-choice`, the 15 marks of OP-01. The loop parked for 12 hours on the first of these.
- **Priority check:** D-039's order holds and D-050 and D-056 still give the earliest real feedback: the operator looking at the demo. That look is only worth having if the mark means something on text nobody moved, which no record shows. ZP-13 (can a local model read the zones) stays the next row once access comes, but it is not the only analysis row: D-058 set aside further null variants, not every test. The critical path gains ZP-14 ahead of ZP-13 while ZP-13 is blocked.
- **Biggest risk the loop can reduce now:** that the flag's figures are a property of machine-moved paragraphs and say nothing about the paragraphs the demo marks. Every AUC so far compares a planted move with unmoved text; the precision of the mark on real text is unmeasured, and it is the only thing the operator will see.
- **Decision:**
  1. **ZP-14** (row in `docs/todo-09-corpus.md`, criteria frozen there): on the three kinds, flagged real paragraphs against unflagged controls of the same sections, judged by the two D-019 cloud readers with a prompt that names no zone and no flag, with machine-moved paragraphs as the check that the judges can see a move at all; and zone labels for the rest of those kinds' eligible paragraphs. No operator key is needed (D-019's cloud exception for trials).
  2. **"New reports" is read as the rest of the corpus:** there is no report outside the 65 documents but five demo-only causeries; ZP-01 drew 2,500 of 4,156 eligible paragraphs under a cap, so social-science and computing are almost fully drawn (483 of 496, 437 of 447) and the undrawn remainder is mostly engineering (about 983). Whether the demo shows more reports follows ZP-14's reading, as an editor row.
  3. **The grounds flag is not resumed.** D-039 (operator) resumes it after the primary focus works; a flag above its nulls in half the kinds, on planted moves only, is not that. If ZP-14 reads "points at paragraphs readers would move", the planner raises the question to the operator then.
  4. **"3 of 6 kinds" is left as it is:** five reads agree and no further null variant is run (that ruling of D-058 stands; D-059 reorders D-058's sequence only while ZP-13 is blocked, and ZP-14 is a test on real text, not a null). The mark stays limited to kinds with a shown order and keeps its strength line; whether it stays on the demo at all is ZP-14's reading, not another null.
- **Whose this is:** the planner's, on LLM-built readings; the instruction to find analysis that needs no key is the loop manager's. No expert and no operator judged anything in it.
- **Unchanged:** D-019, D-023, D-031, D-034, D-039, D-050, D-056, D-058.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's choices (D-031).

## D-060 — After ZP-14: zones stay descriptive only, order analysis stops, and the next analysis row measures the instrument's ceiling on stored judgments (2026-12-09, planner, strategic evaluation on the strong model, D-014; on the loop manager's instruction under D-031; written down in supervised round 2 of the current run; the loop manager's concurrence is owed)

- **Observed:** ZP-14 (PR #1159; D-023 audit: the reading stands) read the out-of-order flag as *noise on real text*: precision 0.063 against 0.048 for controls, difference +0.016 [−0.034, 0.064]. Its instrument cleared its bar only just: moved minus unmoved +0.220 [0.124, 0.344], judge kappa 0.103 on the positive control and 0.013 on the flag pairs; engineering alone read instrument blind. LLM-built throughout, no expert judgment.
- **Biggest risk now:** that ZP-14's null is the stand-in judges' and not the flag's. A judge pair that only sees a planted move a fifth of the time above base cannot show a flag that is moderately useful.
- **Decision:**
  1. **Zones are descriptive only.** No product claim of order rests on them; the demo's order mark is off by default and shown only behind a labelled test switch (DE-22), which settles what D-059 item 4 left to ZP-14's reading.
  2. **Order analysis stops.** No further null, variant or real-text run of the order flag is planned. Item 3 may reopen it only if its pooled reading is that the ceiling is too low to read or that ZP-14 cannot rule out a useful flag; the loop manager decides.
  3. **Next analysis row: ZP-15**, an instrument-ceiling check computed only from ZP-14's stored judgments and plan (no call, no new label): how large a flag effect ZP-14's judges could have shown, and whether ZP-14's interval excludes a flag worth having at that ceiling. Criteria frozen in the row, set with ZP-14's figures in view (said so in the row).
  4. **Edge placement on real text** (PL-01 to PL-06's signal, so far machine-planted only) is considered only if a test of it on real text reads testable; that needs D-051 lifted, which is not decided here.
- **Whose this is:** the planner's, on LLM-built readings. No expert or operator judged anything in it.
- **Unchanged:** D-019, D-023, D-031, D-034, D-039, D-050, D-051, D-056, D-058, D-059.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's choices (D-031).

## D-061 — After ZP-15: order analysis is closed; the next two tests wait on the operator; no null tails, post-hoc bounds or new pages meanwhile (2026-12-09, the loop manager's ruling under D-031 adopting a strong-model evaluation, recorded by the planner in supervised round 4, a diagnosing round)

- **Observed:** ZP-15 (PR #1162; D-023 audit: the reading stands) read *ZP-14 rules out a flag worth a third of the ceiling*: r 0.072 [−0.192, 0.286] against the bar of 1/3. A post-hoc bound on LLM-built stand-in judges; the margin is small and rests on the joint resample the row froze (the audit's sensitivity figures are in the record). DE-22 (PR #1163) took the order mark off the demo; it shows only behind a labelled test switch.
- **Ruling (the loop manager's, dashboard news of 2026-12-09, until this entry only a news line):** the read-only strong-model evaluation of 2026-12-09 (Fable, private `output/eval_20261209/report.md`; LLM-built, no expert or operator judgment) is adopted. Order is closed in one round: ZP-15 merged, the mark off, the demo being zone bands as description, the epistemic highlights and the placement hints. Stopped: null-variant tails, post-hoc bounds, LLM judges offered as proof of usefulness, new pages while three sit unmarked, triple reviews of one-shot runs, demo polish beyond the contrast fix, and concurrence bookkeeping.
- **What follows, in the evaluation's order:** (1) a kill test of the grounds flag on the EP-46 operator page (kill: precision under 0.5 or lift under 0.2), only if the operator agrees to un-park the flag, which D-039 parked; (2) ZP-13 widened to the zones and the critic on a local model, when `local-reader-access` comes (kill: local zone kappa under 0.40 or dependence change under 0.40); each would get its own row with criteria frozen first (D-034). Neither can start today.
- **D-056:** the analysis is blocked on the operator for both, and the round's news says so. The planner does not fill the gap with a further read of order or of placement (D-051 item 4, D-060 item 2).
- **D-060:** item 2's reopening condition did not occur (pooled reading (2)). The ruling's news line names D-060 and adopts its direction; the planner reads that as the concurrence D-060 said was owed.
- **Whose this is:** the ruling is the loop manager's, on an LLM-built evaluation; the wording here is the planner's. No expert and no operator judged anything in it.
- **Unchanged:** D-019, D-023, D-031, D-034, D-039, D-050, D-051, D-056, D-058, D-059, D-060.
- **Overturn:** the operator may overturn any item (D-031).

## D-062 — ZP-13 unblocked and widened: local reader c0.qwen4-35b-a3b on zones and on the critic's dependence (2026-12-09, the loop manager's restart message passing the operator's choice; recorded by the planner in supervised round 1)
- **What came:** the operator put `LOCAL_LLM_API_KEY` in `.env` (gateway 192.168.0.94:9292, auth verified by the loop manager) and named the alias `c0.qwen4-35b-a3b`. This answers `local-reader-access` and is the opt-in of invariant I9 for ZP-13's run.
- **Card rule:** c2 is busy with another project: never request a c2 alias or split variant; read `/running` first and wait rather than evict.
- **Widening:** ZP-13 gains part C (EP-43 rule B with the local critic) and two kills from the evaluation's T2: local zone kappa against agreed labels under 0.40, or dependence change under 0.40 (or fewer than 30 tested). The row's "send only when the alias is reported loaded" rule is amended: the named alias may be requested when `/running` shows nothing on c0. Frozen in the row before any call (D-034).
- **Lane:** a Claude lane (Codex limited to 2026-12-11, D-008); harness change under strong-model review (D-014, D-019 option B), run record review-gated and merged before any corpus call.
- **Unchanged:** D-019, D-023, D-034, D-039, D-056, D-058, D-061 (order analysis stays closed).

## D-063 — ZP-13 amended before any call: the zone kill in code, the card read before every request, presence penalty 0 (2026-12-09, the planner in supervised round 3, after the strong-model review of PR #1166)
- **What the review found (head 68097b4, needs-fix):** the record states part Z's kill but the frozen module does not apply it, and it could not be added after `label`; `/running` is read once per command, so a model another user loads on c0 mid-run would be evicted by the next request, against D-062's card rule; the gateway's presence penalty of 1.5 applies to every request because the body sets only temperature 0.
- **Decided (D-034: before any call, no local label or answer known):** the kill is computed in `read` (not a number: reported as not computable, decides nothing); `/running` is read before every chat request in both parts; the body gains `presence_penalty` 0, so that a kill is not caused by a server setting the cloud readers did not have; only an alias beginning `c0.` is requested. Both parts are frozen again and the record carries the new sha256s.
- **D-019 and the hybrid serving:** the alias the operator named runs with its token embeddings and the expert weights of blocks 18 to 39 on CPU and the rest on card c0. The planner reads D-019 as met: it rejects CPU-only serving for its slowness, the operator named this alias, and the row rests GPU serving on that naming. The record states it as a fact and a limit on the speed figures. The operator may name another alias; that is a new row (the gateway also lists an `-iq4` variant).
- **Lane:** repair A201 (Claude lane, D-008) on PR #1166's branch; second strong-model review before merge; the record is promoted in a PR of its own after that.
- **Unchanged:** D-062's kills and bars, D-019, D-023, D-034, D-058.

## D-064 — ZP-13 part C: no `sent` line without a request, and a reached cap ends nothing (2026-12-09, the planner in supervised round 5, a diagnosing round, after the second strong-model review of PR #1166)
- **What the review found (head 865a36f, needs-fix, 1 blocking, 1 minor; issuecomment-7559364542):** D-063's six points and F6 hold, and both freezes pin the modules at that head. In part C, after a waiting stop, `epistemic_critic2.run_calls`' pool keeps taking queued jobs until they are cancelled; each writes a `sent` line and counts toward the call cap with no request made. On the reviewer's synthetic loopback probes repeated stops used the cap up, `run` then wrote `done.json` with 31 of 40 labels and `read` gave a reading on 31. `run` does not look at `stopped_at_cap`. With under 30 items tested the kill would fire falsely. Part Z is not affected.
- **Decided (D-034: before any call, no local label or answer known):** in part C a `sent` line is written only for a request that is about to be made (at most the one job in flight at a stop, as `epistemic_critic2` writes it; stated as a limit), so a stop costs the cap at most one call; when the cap is reached with a job still without an outcome, `run` writes no `done.json`, reports it as a stop that is the planner's to decide, and `read` keeps refusing: a cap never decides a reading. `epistemic_critic2.py` stays unchanged. A test for the `/running` read before a retry of the same job (N2). Part C is frozen again and the record carries its new sha256; part Z's freeze stands if its module is unchanged.
- **Lane:** second repair A202 (Claude lane, D-008) on PR #1166's branch; a strong-model review of the delta before merge; the record is promoted in a PR of its own after that.
- **Unchanged:** D-062's kills and bars, D-063, D-019, D-023, D-034, D-058.

## D-065 — FL-02: the flag page rebuilt as review comments beside the text, on the operator's feedback (2026-12-09, the operator's words passed by the loop manager; choices marked as the planner's are the planner's, D-031; recorded in supervised round 5)
- **The operator on `flags-r313-c` (EP-46), as the loop manager passed it:** "I do not get the format, what is the comment / feedback related to the content and which specific section does it target. Better user experience would be colorized segment and then a comment bubble on the side targeting the highlighted segment." And: "E.g. similar as Word file comments or such."
- **Instruction (the loop manager's wording of it):** a new row FL-02, the one editor/page lane, ahead of other editor work: the same 30 items as a reading view in the manner of Word or Google Docs review comments. The text reads normally in the main column; each target sentence has a soft coloured highlight; a comment card sits in the right-hand margin, aligned to its highlight and joined to it by a thin connector line; clicking a card or a highlight focuses both. Each card shows a reviewer label ("Reviewer (LLM)"), the comment in one sentence, and useful / not useful / unsure buttons. Blind: every one of the 30 items, controls included, gets a card of the same form, written by the same model with the same prompt, one call per item; the scoring key stays private. Same document, same items, same kill bars (precision under 0.5 or lift under 0.2). Top line: "Each bubble is an LLM's comment on the highlighted sentence. Is it useful to you as writer or reviewer?" Light and dark contrast as DE-17. The loop manager checks screenshots before the operator is told.
- **The planner's reading of D-039 and D-061:** D-061 allowed the grounds-flag kill test on the operator's page only if the operator agreed to un-park the flag. The operator's own feedback on that page, with the kill bars kept, is read as that agreement for this one test; it opens no critic or G-02 lane. D-061's stop on new pages is read as not covering this: FL-02 rebuilds the page the operator already holds, at the operator's own request, with the same items and bars, and adds no new test; it runs beside the analysis lane and blocks nothing in it (D-050). The loop manager may correct this; the dashboard item `grounds-page-unpark` is left for the loop manager to close.
- **The planner's choices, frozen in row FL-02 before any comment is written (D-034):** the commenter is deepseek-v4-flash (the critic EP-43 left standing; its 30 verdicts chose the items) at temperature 0; its prompt is given the passage and the target sentence and never the critic's verdict or the item's kind; the text shown is the 30 items' audited passages in document order, not the whole document (the passages were cleaned and audited; the rest was not); no word-list highlights (one colour, one meaning); unsure counts as not useful, as EP-46.
- **One test, not two:** the operator's marks on FL-02's page are the reading; marks on `flags-r313-c`, if any, are reported beside and decide nothing; EP-46 closes as superseded when FL-02's page is served.
- **Unchanged:** EP-46's kill bars and its served page (kept until FL-02's page is served); D-039 and D-061 apart from the reading above; D-023 (strong-model audit before the page is served); D-034; D-050 and D-056 (the analysis lane runs beside: ZP-13).

## D-066 — ZP-13 switched to c0.qwen4-35b-a3b-iq4 (2026-12-09, operator via the loop manager's restart message; recorded by the planner)
- **What came:** `c0.qwen4-35b-a3b` passes health but stopped answering in time (110 s hang; earlier replies took 30–68 s; A204's attempts timed out). `c0.qwen4-35b-a3b-iq4` (the operator's Qwen 4 at 4-bit) is loaded on c0 and replies warm in 0.6 s. The operator ruled: switch ZP-13 to it as a disclosed deviation, stop A204's retry driver, relaunch labelling; c2 untouched; c0's muse-glimmer may be evicted.
- **Done:** both private freezes redone with the new alias (old ones kept as `freeze.q8-superseded.json`); the run record carries the new sha256s, model fields and a `deviation` field. The Q8 alias had answered 3 jobs (18:38–18:41 UTC); those are set aside as `label.q8-superseded.jsonl` and not used, so the pass is one model throughout. No bar, threshold or module changed; the row's clause "a second model is a new row" (D-063 names the `-iq4` variant) is set aside on the operator's ruling.
- **Limit:** this record change was not strong-model reviewed before the run (operator's instruction); the D-023 audit must check it, and the lane's PR review covers the record. The D-034 gate was not met for this amendment: committed 4 s before the first call, not reviewed or merged first; `confirmed_by`/`confirmed_at` still describe the Q8 record.
- **Audit (supervised round 4, strong model, issuecomment-7569322625):** part Z recomputed from the private logs: pass, quotable with its limits; the Q8_0 limit in `results.json` does not apply to this run.

## D-067 — Strategic round: while two answers are owed by the operator, the analysis lane checks the role instruments against human labels on public data (BM-04) (2026-12-10, planner, strategic round on the strong model, D-014; on the loop manager's instruction under D-031 and D-008)

*(D-066 is taken by PR #1174, not yet on main.)*
- **Observed on main (949d576):** no gate reads `passed`; phase 0 is open. Sentence moves read WEAK (D-046), order analysis is closed (D-060, D-061), placement reads are stopped (D-051). ZP-13's record and its part Z audit are on PR #1174, which waits for the operator to undraft it; main carries only the part 174 note of `docs/todo.md`, and no reading here rests on them. The first human judgment of the project, the operator's marks on `flags-r313-d` (FL-02), is owed. The loop stood for about four hours on these two items.
- **Priority check:** D-039's order and D-050 hold. The earliest real feedback is still the operator's marks and PR #1174, and neither is the loop's to move. D-061 left "the next two tests" with the operator and stopped null tails, post-hoc bounds, LLM judges offered as proof, and new pages; it did not stop every analysis row. Waiting is not the answer either (D-008, D-056; the loop manager's instruction of 2026-12-10: the next executable item that needs neither PR #1174 nor an `[H]` decision, on a Claude lane; part L excepted, item 2). `docs/todo.md`'s Critical path section gains a line that names BM-04 as the analysis row, ahead of any editor row, while the two answers are owed.
- **Biggest risk the loop can reduce now:** that the instruments themselves (a model reading roles from a list, a probe on sentence vectors) do not measure roles, and that every figure so far only shows models agreeing with models. D-027 (operator) asked for an anchor outside the models; the strong-model evaluation of 2026-12-09 (LLM-built) named the instrument as the first blocker. On the own corpus only the operator can supply a human judgment (D-026 rules out human labels as ground truth there, and the planner does not touch that). Human labels of sentence roles do exist on public data, and row BM-04 has asked for exactly this check since revision 1 and was never run.
- **Decision:**
  1. **BM-04 runs now**, re-scoped and frozen in its row (`docs/todo-08-evaluation.md`): CSAbstruct, part P (the project's probe on BGE-M3 vectors against position and length) and part L (the local reader against the human labels), with bars and the consequence of each reading stated before any figure. A component check, no gate, no flag.
  2. **Network and I9, the planner's reading:** the fetch of three public files sends no corpus text, report or key; I9 guards the reports and the corpus, and `[verification] environment` describes the gate, which stays offline. Part L sends public abstracts to the operator's gateway under ZP-13's card rule and alias; the alias is the `-iq4` variant, whose naming is D-066 on PR #1174 and not on main, and which was named for ZP-13; so part L and any chat request on that alias, from any module, wait until D-066 is on main or the operator names the alias for BM-04 (dashboard item `bm04-alias`). The fetch, the harness and part P do not wait. The operator may withdraw either.
  3. **Not done:** no new read of order or placement, no page, no second model or dataset, no cloud call. The grounds flag stays where D-065 left it.
- **Whose this is:** the planner's, on the loop manager's instruction. No expert and no operator judged anything in it.
- **Unchanged:** D-019, D-023, D-026 (own corpus), D-034, D-039, D-050, D-051, D-056, D-060, D-061, D-062 to D-065.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's choices (D-031).

## D-068 — BM-04 may use the alias c0.qwen4-35b-a3b-iq4 (2026-12-11, operator; passed by the loop manager, recorded by the planner in supervised round 13)

- **Ruling (the operator's words, verbatim):** "BM-04 may use c0.qwen4-35b-a3b-iq4".
- **What it settles:** the alias condition of D-067 item 2 and of row BM-04 (`docs/todo-08-evaluation.md`), the second branch: "the operator names the alias for BM-04". Dashboard item `bm04-alias` is closed. Part L no longer waits on D-066 or PR #1174.
- **What follows:** a PR changing only `experiments/preregistration/public_roles.json` fills `opt_in` citing this entry and D-067 item 2, strong-model reviewed; then `label` (its first act the one invented-abstract request) and `read`, one pass each, as a Herdr lane; the D-023 strong-model audit before the reading is reported.
- **Bounds:** as passed with the ruling: card c0 only, never `c2.*`. The planner's reading, from D-062 to D-064 and the row: no split alias either; ZP-13's card rule holds unchanged (`/running` read before every chat request, nothing evicted), and so do the row's cap, prompt and bars. The ruling names the alias for BM-04 only.
- **Not settled by this:** PR #1174 (still a draft, `pr-1174-draft-merge`) and D-066 on it; ZP-13's own record.
- **Whose this is:** the ruling is the operator's; the reading of what it settles and what follows is the planner's.
- **Unchanged:** D-019, D-023, D-034, D-062 to D-064, D-067.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's readings (D-031).

## D-069 — Local compute goes through gpuqueue (2026-12-11, operator; passed and recorded by the loop manager)

- **Ruling (the operator's words, verbatim):** "ensure gpuqueue is used from now on. New sessions should be aware of it by default."
- **What it means here:** every heavy local job (GPU/CUDA, llama-swap LLM runs, TEI/Infinity batches, MinerU, large CPU/RAM jobs) runs under a `gq` lease, normally `gq run -c <claim> -e <estimate> -n "<row/lane>" -- <cmd>`. The rule lives in AGENTS.md ("Local compute"), so every planner and lane, Claude or Codex, reads it by default.
- **For planners:** a lane that touches local compute names its claim and estimate in the assignment; review checks the result names the lease. Lane drivers that call the local gateway are wrapped in `gq run`.
- **Unchanged:** D-062 to D-064 and D-068 (card c0 only, never `c2.*`).

## D-070 — Strategic round: with ZP-13 on main, the next analysis row puts the local reader on sentence moves (MV-18); the reader is the operator's to name (2026-12-11, planner, strategic round on the strong model, D-014; delegated, D-031)

- **Observed on main (after PR #1193 and PR #1174):** no gate reads `passed`; phase 0 is open. What the records support, all LLM-built but for BM-04's crowd labels, no expert or operator judgment: a local model agrees with each cloud reader on paragraph zones about as well as they agree with each other (ZP-13 part Z, kappa 0.58 to 0.62, with their agreed labels 0.763; agreement, not correctness) and agrees with the crowd's sentence role on public abstracts at kappa 0.637 (BM-04 part L); the local critic's dependence on its grounds is NOT DECIDED (ZP-13 part C); on the stored vectors MV-16's probe did not recover zones, ZP-01 could not tell at this size (one half killed, the other not), ZP-02 found that context adds nothing, and on abstracts the vectors add nothing to position and length (BM-05). Order is closed (D-060, D-061), placement reads are stopped (D-051), and sentence moves read WEAK with cloud readers (MV-16, D-046). Owed by the operator: the FL-02 marks (`fl02-marking`), the 15 marks of OP-01, `D-052-item-4-choice`, `D-046-moves-reader`.
- **Priority check:** D-039's order holds: role first. The earliest real feedback is still the operator's marks on FL-02, which the loop cannot move. Of the loop's own rows, the paragraph route under option A has ended in description (zones readable, no order shown), so the next figure that bears on D-039's first step is at the sentence level, where D-046 item 4 left one cause untested: the reader. `docs/todo.md`'s Critical path gains a line naming MV-18 as the analysis row.
- **Biggest risk the loop can reduce now:** that the project stops at "sentence moves do not hold" on the strength of one cloud reader read with thinking off. MV-16's Km 0.292 came with MiniMax agreeing with its own re-read at 0.45; the product's first overlay (architecture section 1) is the sentence's move. A reader that agrees with crowd labels on public abstracts at kappa 0.637 (five coarse roles, not this inventory) did not exist when D-046 was written; it does now.
- **Decision:**
  1. **MV-18** (row in `docs/todo-09-corpus.md`, rule frozen in packet R313/A215 before any local label of a corpus sentence): the local reader reads MV-16's 733 main-draw sentences with MiniMax's prompts, compared with MV-16's stored cloud labels; no cloud call; MV-16's bars unchanged (0.55 and a lower end of 0.40 to hold, both under 0.40 to not hold); each reading's consequence stated in the row.
  2. **The reader is the operator's to name** (D-019, D-044 item 4, D-046 item 4; D-068 named the alias for BM-04 only). Step 1 (module, tests, freeze, draft record; no request to any model) runs now, as BM-04's step 1 did; `label` refuses until the record's `opt_in` cites the operator's naming. Dashboard item `D-046-moves-reader` is restated with the planner's recommendation changed from "no" to "yes, `c0.qwen4-35b-a3b-iq4`": the reason D-046 gave for "no" (stay at zones and placement until SQ-01 and OP-01 are read) is spent for SQ-01 and the zone route; its OP-01 half still stands (the 15 marks are owed) and is not waited on.
  - **Amends D-046 item 4** ("the planner plans no further move-reading run"): the planner now plans one, MV-18; the reader stays the operator's to name.
  3. **The run takes a `gq` lease** (D-069): claim `llm=<alias>`, the lease id in the record.
  4. **Not done:** no read of zones, order or placement (D-051 item 4, D-060 item 2), no null tail, no post-hoc bound, no page (D-061); the grounds flag stays where D-065 left it, and part C's NOT DECIDED leads to nothing; no second model.
  5. **`D-052-item-4-choice`:** ZP-13 part Z answers the one question that brief left open under option A (a local model can read the zones). The choice itself stays the operator's; the brief is not rebuilt (D-061: no new pages).
- **Whose this is:** the planner's, on LLM-built readings. No expert and no operator judged anything in it.
- **Unchanged:** D-019, D-023, D-026, D-034, D-039, D-046 items 1 to 3, D-050, D-051, D-056, D-060, D-061, D-062 to D-069.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's choices (D-031).

## D-071 — MV-18 may use the alias c0.qwen4-35b-a3b-iq4 (2026-12-11, operator; passed by the loop manager, recorded by the planner in supervised round 3)

- **Ruling (the operator's words, verbatim):** asked to name MV-18's reader, with `c0.qwen4-35b-a3b-iq4` recommended (dashboard item `D-046-moves-reader`), the operator answered "Yes, as recommended".
- **What it settles:** the naming D-070 item 2 and row MV-18 (`docs/todo-09-corpus.md`) left to the operator: MV-18's local reader is `c0.qwen4-35b-a3b-iq4`. Dashboard item `D-046-moves-reader` is closed.
- **What follows:** a record-only PR promotes `experiments/preregistration/moves_reader_local.draft.json` to `moves_reader_local.json` with the alias and an `opt_in` citing this entry, strong-model reviewed and merged before `label`; then `label` and `read`, one pass each, as a Herdr lane under `gq run -c llm=c0.qwen4-35b-a3b-iq4` (D-069); the D-023 strong-model audit before the reading is reported.
- **Bounds:** as passed with the ruling: card c0 only, never c2; under a `gq` lease (D-069). The planner's reading, from D-062 to D-064 and the row: no split alias either; the card rule, cap, prompts, population and bars of the row hold unchanged. The ruling names the alias for MV-18 only.
- **Not settled by this:** `fl02-marking`, the 15 marks of OP-01, `D-052-item-4-choice`.
- **Whose this is:** the ruling is the operator's; the reading of what it settles and what follows is the planner's.
- **Unchanged:** D-019, D-023, D-034, D-046 items 1 to 3, D-062 to D-064, D-069, D-070.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's readings (D-031).

## D-072 — MV-18 is read "does not answer steadily"; nothing follows from it; whether the same sentences are read again with a larger reply budget is the operator's (2026-12-11, planner, supervised round 5, a diagnosing round on the strong model, D-012, D-014; delegated, D-031)

- **Observed:** MV-18 ran once (PR #1198, merge a7c8065; `docs/discovery/moves-reader-local-r313.md`). The local reader `c0.qwen4-35b-a3b-iq4` left 144 of 733 sentences unanswered (0.196, bar 0.10), so the row's first reading applies: "the local reader does not answer steadily on sentence moves". The D-023 audit on the strong model passes (0 material, 5 minor) and adds the causes by count: 120 of the 144 come from 25 jobs whose reply was cut at `max_tokens` 4096 on all three attempts, 24 from 5 jobs whose short reply did not parse. On the 544 sentences all three readers answered, kappa(L, M) is 0.301 [0.235, 0.362], kappa(L, D) 0.385 [0.327, 0.455] and kappa(M, D) 0.284 [0.226, 0.343]; under this reading these decide nothing, and the 544 are a set thinned by 12 sections' worth of items, not at random. All of it is LLM-on-LLM; no expert and no operator judged anything.
- **Decision:**
  1. The row's stated consequence holds: nothing follows; no rerun and no second model under MV-18. MV-18 is closed as read.
  2. The planner does not overturn its own frozen "no rerun" on figures it has now seen. The audit shows the reading turned on the reply budget, which the row fixed before any local reply existed. Whether a **new** row may read the same 733 sentences once more with the same reader, prompts, bars and comparison labels and only a larger reply budget, under a new freeze and strong-model review, is put to the operator as `mv18-token-budget`. **Recommended: yes**, as one run of about an hour on card c0 under a `gq` lease, because it turns a non-reading into a reading. Said with it, so nobody expects more: on the 544 answered sentences both kappas with the local reader have their interval's upper end under 0.46, against a bar of 0.55 to hold, so the likely readings are "do not hold" or "cannot tell", and a row frozen now is frozen with those figures in view and must say so.
  3. Until that is answered, no analysis row on D-039's step 1 can be planned by the loop: the paragraph route ended in description (D-060, D-070), order is closed (D-061), placement reads are stopped (D-051), and the sentence route waits on item 2. The earliest real feedback is still the operator's marks on FL-02 (`fl02-marking`). The round's news says so (AGENTS.md, D-056).
  4. Beside it, a tooling row the loop can do alone: **LP-13** (`docs/todo-01-experiments.md`), a runner that runs the gate's tests in parallel processes, because the gate's 18 to 29 minutes have exceeded a lane's 20-minute background limit and three supervised rounds ended as waits on a lane running it. Whether the runner becomes the configured gate is decided on its figures.
- **Whose this is:** the planner's, on LLM-built readings and a strong-model audit.
- **Unchanged:** D-019, D-023, D-034, D-039, D-046 items 1 to 3, D-050, D-051, D-056, D-060 to D-071.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's choices (D-031).

## D-073 — The parallel runner is the configured gate (2026-12-11, planner, supervised round 9, a diagnosing round, D-012; delegated, D-031)

- **Observed:** on one head (32a6b54, PR #1202) the serial gate and `scripts/run_gate.py --jobs 8` both pass with equal counts: 4326 run, 21 skipped; 1094 s against 188 s, peak single child 168 MiB. The same equality held on a431525 (4320 and 21), where the runner also found a real defect the serial run hides (two test files that pass only in a shared process, fixed by LP-14). The serial gate's 18 minutes and more are close to a lane's 20-minute background limit, and five supervised rounds of 2026-12-11 ended as waits on a lane that was running it (parts 183 to 186 of `docs/todo.md`).
- **Decision:**
  1. `.agent/config.toml` `[verification]` and the `test` key of `CLAUDE.md` name `python3 scripts/run_gate.py --jobs 8`. A full run takes a `gq` lease (`-c cpu:8`, D-069); a packet names the lease line as before.
  2. `python3 -m unittest discover -s tests` stays valid evidence and is the fallback when the runner itself is in doubt (a PR that changes `scripts/run_gate.py` runs both once and compares counts).
  3. Known difference, accepted: each test file runs in its own process, so a test that fails only through another file's leftover state is no longer seen, and a test that passes only through it now fails. The second kind is the defect worth seeing.
- **Whose this is:** the planner's, on two measured runs; row LP-13 left it to the planner.
- **Unchanged:** D-002, D-010, D-014, D-069; a skipped check is not a pass.
- **Overturn:** the operator or the loop manager (D-031), by restoring the two lines.

## D-074 — One new frozen read of MV-18's sentences with a larger reply budget: row MV-19 (2026-12-11, operator; passed by the loop manager, recorded by the planner in supervised round 11)

- **Asked:** `mv18-token-budget` (D-072 item 2): may a new row read the same 733 sentences once more, with the same reader, prompts, bars and comparison labels and only a larger reply budget (about an hour on c0)? Recommended: yes.
- **Ruling (operator):** "as recommended": yes. One new frozen read, `c0.qwen4-35b-a3b-iq4` only, under a `gq` lease (D-069).
- **How the planner sets it up (planner, delegated, D-031):** row MV-19 (`docs/todo-09-corpus.md`) is MV-18's frozen rule unchanged, except for three things: `max_tokens` 16384 (was 4096; 120 of MV-18's 144 unanswered sentences came from replies cut at 4096), timeout 900 s (so a full-length reply is not cut by time instead), and a fresh output folder `output/moves/mv19-r313/`. Same population and input hashes, prompts, alias, card rule, cap 450, attempts, seed, bars, readings and consequences. The row is frozen with MV-18's figures in view and says so: on the 544 answered sentences both kappas with the local reader had their upper interval end under 0.46, against a 0.55 bar, so the likely readings are "do not hold" or "cannot tell".
- **Order:** step 1 (module, tests, freeze, confirmed record whose `opt_in` cites this ruling; no request) as a lane PR under strong-model review (D-014, D-019 option B) and merged before any request; then `label` and `read` once as a lane under `gq run -c llm=c0.qwen4-35b-a3b-iq4`; then the D-023 strong-model audit before the reading is reported. Nothing follows from MV-19 beyond the readings' stated consequences; no further rerun.
- **Unchanged:** D-019, D-023, D-034, D-039, D-050, D-069, D-071, D-072 items 1, 3 and 4. MV-18 stays closed as read.
- **Whose this is:** the ruling is the operator's; the row's set-up and the reading of what follows are the planner's.
- **Overturn:** the operator.

## D-075 — FL-02 is settled without marks: the grounds flag depends on genre; a reference-aware variant follows MV-19 (2026-12-11, operator; passed by the loop manager, recorded by the planner in supervised round 4 after the supervisor's restart)

- **Asked:** `fl02-marking`: the operator's 30 marks on the page `flags-r313-d` (row FL-02, `docs/todo-01-experiments.md`).
- **Ruling (the operator's words, verbatim, two messages):** "I think the comments individually are valuable. But considering that the case is about investigation which have multiple sources and in reality the report is referring to the other reports and existing evidence. Thus the comments are not really valid." Then, accepting the loop manager's recommendation: "Yes, I will not mark the 30. it does not make sense. But if the written document would be a sole individual document then the comments would be totally valid".
- **What it settles (as agreed between the operator and the loop manager):**
  1. This is FL-02's verdict. The 30 marks will not come; `fl02-marking` is closed. The grounds flag as built fails on investigation reports because it cannot see context (their claims rest on cited reports and existing evidence), not because it is noise.
  2. The operator judges the comments valid for a self-contained document. Recorded: the flag's validity depends on genre, that is on whether a text is meant to stand alone or to build on sources.
  3. After MV-19 (moves stay first, D-039) the planner plans a reference-aware variant: a claim counts as grounded if it cites a report or evidence, and the output is reframed to "rests on an external source: check the reference". It is frozen before it runs (D-034) and tested once on fresh passages, not on these 30. Row FL-03.
- **The planner's readings (not the operator's words):** FL-02 ends with no tally, no precision and no lift: `summary` is not run and the row's frozen reading is not produced (moved here from item 1 in supervised round 6, a nit of PR #1207's review: this is the planner's inference from the ruling). The verdict is the operator's judgment of the page as a whole, on one document of one genre and 30 comments by a single LLM commenter; it is not a count and gives no figure. It does not test the self-contained case: that the flag is valid there is the operator's stated expectation, not a result. It leaves EP-46's and FL-02's limits as written (the commenter said grounds were missing on 29 of 30 items). FL-03 is an analysis row behind MV-19 and its D-023 audit; it is not started while MV-19 runs, and the grounds flag stays second to moves, structure and placement (D-039).
- **Not settled by this:** the 15 marks of OP-01, `D-052-item-4-choice`, `grounds-page-unpark`, PR #922.
- **Whose this is:** the ruling and the verdict on the comments are the operator's; the readings, the row FL-03 and its order are the planner's.
- **Unchanged:** D-019, D-023, D-034, D-039, D-050, D-065, D-074.
- **Overturn:** the operator may overturn any item; the loop manager any of the planner's readings (D-031).

## D-076 — MV-19 is read "sentence moves do not hold with the local reader either"; no further move-reading run; FL-03's rule is frozen (2026-12-11, planner, supervised round 6, a diagnosing round on the strong model, D-012, D-014; delegated, D-031)

- **Observed:** MV-19's one run (R313/A221, PR #1208, record `docs/discovery/moves-reader-budget-r313.md`) read "sentence moves do not hold with the local reader either": L unanswered 0.026 of 733; kappa(L, M) 0.310 [0.251, 0.366], kappa(L, D) 0.384 [0.344, 0.424], kappa(M, D) 0.289 [0.237, 0.339] on the 640 sentences all three answered, 25 documents. LLM-on-LLM against MV-16's stored cloud labels; no expert and no operator judged anything. The D-023 strong-model audit passes with 0 material findings and 72 figures recomputed without a mismatch. Its two findings that bear on the reading: the local reader's labels shifted after a mid-run restart (kappa 0.876 against its own MV-18 labels on 589 sentences), and kappa(L, D) lies 0.016 under the 0.40 bar, inside that noise; "hold" (0.55) is out of reach in every variant.
- **Decided:**
  1. The reading stands as the frozen rule gives it, reported with the audit's two findings. D-074 allows no further rerun, whatever the reading.
  2. As the row's consequence says: the planner plans no further move-reading run, and raises to the operator that D-039's step 1 stays at paragraph zones as description (D-060) unless the inventory or the unit changes. Dashboard item `mv19-step1-zones`, recommended: yes. Until the operator answers, nothing is built on sentence moves and nothing changes in D-039.
  3. FL-03 (D-075 item 3) is planned now, as D-075 ordered it behind MV-19 and its audit. Its full rule is frozen in `docs/todo-01-experiments.md` and the two prompts in `experiments/grounds_reference_prompts.json`, before any comment exists. The planner's choices, each open to overturn: the test is LLM-judged (one MiniMax-M3 judge with the same definition of a citation), and the operator is not asked for marks, because the operator has just declined 30 marks and D-023 keeps unproven output away from them; the fresh passages are EP-43's fresh sample, so no new corpus text reaches a provider; the genre is the corpus as it is; a pass leads only to a proposal for a short look, in a new row.
  4. This round's diagnosis: cause class **executor-limit** in its last minutes only. Lane A221 was healthy and working when round 5 waited; it opened PR #1208 at 21:54 UTC and Codex then hit its usage limit (until 2026-12-12 01:26 UTC) before writing its result file. The planner wrote the result file from the PR and the pane and checked leases and hashes. FL-03's lane runs on Claude (D-008).
- **Limits:** as in the MV-19 row and the FL-03 row. The bars of FL-03 are the planner's, set without a pilot.
- **Whose this is:** all of it is the planner's; the operator's part is the answer to `mv19-step1-zones`.
- **Unchanged:** D-019, D-023, D-034, D-039, D-050, D-060, D-069, D-074, D-075.
- **Overturn:** the operator any item; the loop manager any of the planner's choices in item 3 (D-031).

## D-077 — FL-03 is read "does not see sources as the judge does", by one item under a lenient judge; the grounds comment stays parked (2026-12-11, planner, supervised round 8, a diagnosing round on the strong model, D-012, D-014; delegated, D-031)

- **Observed:** FL-03's one frozen run (R313/A222, PR #1210, record `docs/discovery/grounds-reference-r313.md`) read "does not see sources as the judge does": A 60, J 21, C 12, J∩C 12; share of J in C 0.571 [0.353, 0.773], bar 0.60; share of C in J 1.0; the commenter's top share 0.45 (FL-02's fault, one message on every item, is gone); kappa 0.634. LLM-on-LLM (deepseek-v4-flash commenter, MiniMax-M3 judge) on 60 items of EP-43's fresh sample; no expert and no operator judged anything. The D-023 strong-model audit (issuecomment-7637232822) passes with notes: every figure recomputed without a mismatch and the procedure held; reading the 21 items of J and a seeded 10 of the rest, the auditor (one LLM) agrees with 16 of the judge's 21, finds 2 borderline and disagrees with 3, and counts 4 real commenter misses among the 9.
- **Decided:**
  1. The reading stands as the frozen rule gives it, and is reported only with the audit's note: the margin is one item, the interval straddles the bar, and the reading is partly an artifact of a lenient judge. It is a statement about agreement with this judge, not about the correctness of the comments.
  2. The row's consequence is applied as written: the reference-aware variant as a prompt change fails; no page, no second prompt in this row, no rerun; the grounds comment stays parked behind moves, structure and placement (D-039) until the operator asks for it. The audit's item judgments are not a second instrument and do not move the bar after the fact (D-034).
  3. Because the row leaves the next step to the operator and the audit's note changes what the reading is worth, the choice is put to the operator as dashboard item `fl03-short-look`: a short look at about 10 of these comments in a new audited row, or stay parked. Recommended: stay parked; the larger part of the operator's objection (a report that as a whole rests on other reports) is not answered by a passage-level prompt either way.
  4. This round's diagnosis: cause class **other**. Round 7 waited on the healthy lane A222, which reported at 22:30 UTC; nothing in the tooling failed.
  5. After FL-03 no analysis row is plannable by the loop: D-039's step 1 waits on `mv19-step1-zones`, the grounds flag on `fl03-short-look` or `grounds-page-unpark`, and the 15 marks of OP-01 are owed. An editor lane does not run in place of analysis (D-050).
- **Limits:** as in the FL-03 row.
- **Whose this is:** all of it is the planner's; the operator's part is the answer to `fl03-short-look`.
- **Unchanged:** D-019, D-023, D-034, D-039, D-050, D-075, D-076.
- **Overturn:** the operator any item; the loop manager any of the planner's readings (D-031).

## D-078 — Sentence moves get further attempts under a stop rule; FL-03 stays parked; OP-01 stays owed (2026-12-12, operator; passed by the loop manager, recorded by the planner in supervised round 1 after the restart)

- **Asked:** three open items. (1) `mv19-step1-zones`: (a) D-039's step 1 stays at paragraph zones as description, or (b) keep trying to make sentence moves work. (2) `fl03-short-look`: (a) stay parked. (3) the OP-01 placement page `placement-r313-b`: (a) the operator will mark it.
- **Ruling (the operator's words, verbatim, as passed by the loop manager):** "1. b, we shall try to make it work futher, fable review, evaluation recommendations. after further rounds we shall pivot to a. 2. a  a is o.k"
- **The meaning passed with it (the loop manager's words, shortened):** first a strong-model review, then an evaluation with recommendations, then the recommended attempts; if they still fail after those rounds, pivot to paragraph zones as description, with a concrete stop rule in the row. FL-03 stays parked. OP-01 stays owed, blocks nothing, and the loop manager checks the page first.
- **Review and evaluation (done in this round):** `docs/discovery/moves-review-d078.md`. Agreement between readers drops at each reader's chunk boundary, where the display starts numbering from 1 again in mid-section. At positions 0 to 4 of a section the three pairs agree at 0.52 to 0.63; at positions 5 to 9 MiniMax and DeepSeek agree at 0.10. The planner recomputed this from the stored outcomes. Post hoc, LLM-on-LLM, no expert or operator judgment.
- **The planner's readings and choices (not the operator's words):**
  1. MV-16's, MV-18's and MV-19's readings stay as their frozen rules gave them, but are no longer cited as evidence that sentence moves fail in context. D-046 item 4 and D-076 are read with this note. D-076 item 2 ("no further move-reading run") is overturned by the ruling.
  2. The attempts are rows MV-20 to MV-22 of `docs/todo-09-corpus.md`, frozen there before any new label exists.
  3. **Stop rule.** At most two reading attempts (MV-20, MV-21) and one instrument repair in total. The loop pivots to (a) without asking again in the cases MV-20's stop rule lists: a "do not hold", a second attempt that reads anything but "hold" once its repair, if any, is used, or a repaired run that is uninformative again. A "hold" whose rival comparison fails goes to the operator. What does not extend it is listed in MV-20.
  4. The readers are those of MV-19. The operator named `c0.qwen4-35b-a3b-iq4` for MV-18 and MV-19 only (D-071, D-074); the planner reads the ruling to run the recommended attempts as covering it for MV-20 and MV-21. Corpus text goes to the two D-019 trial models as in MV-16. The operator or the loop manager may withdraw either before the run.
  5. The ruling has no item numbered 3: its trailing "a is o.k" is read, with the loop manager, as the answer to item 3 (the operator will mark OP-01).
- **Closed:** `mv19-step1-zones`, `fl03-short-look`. **Still owed:** the 15 marks of OP-01, `D-052-item-4-choice`, `grounds-page-unpark`.
- **Whose this is:** the ruling is the operator's; the readings, rows, bars and stop rule are the planner's, on a strong-model review.
- **Unchanged:** D-019, D-023, D-034, D-039, D-050, D-062 to D-064, D-069, D-075, D-077 items 1 and 2.
- **Overturn:** the operator any item; the loop manager any of the planner's readings (D-031).

## D-079 — Operator review pages are the paper itself, with the item highlighted and the decision in a margin bubble; OP-01 is rebuilt so (2026-12-12, operator; passed by the loop manager, recorded by the planner in supervised round 1 after the restart)

- **Asked:** nothing; the operator opened the OP-01 page `placement-r313-b`.
- **Ruling (the operator's words, verbatim, as passed by the loop manager):** "Why again this bad review format? Why not the paper, text highlight and decision in the comment bubble on the side? Ensure there is a ruling that that shall be the default review format. The existing one is very cluttered and bad to use"
- **The meaning passed with it (the loop manager's words, shortened):** the default format for every operator review page is the paper itself, with the item highlighted in the text and the question and decision in a comment bubble in the side margin, like the margin layout of the DE thin demo. Card or list layouts like `placement-r313-b` are not used for new operator pages unless the operator asks. OP-01 is rebuilt in that format with the same frozen items, the same blind mix and controls and the same answers API; `placement-r313-b` is retired by snapshot, not deleted. The loop manager opens and judges the new page before the operator is asked.
- **What it changes:** AGENTS.md carries the rule ("Operator review pages"), so every lane builds to it. Row OP-01 (`docs/todo-09-corpus.md`) gets the rebuild. Pages already listed are not rebuilt by this alone; one that is still to be marked is rebuilt before the operator is asked again.
- **The planner's choices for OP-01 (not the operator's words):**
  1. The whole report is shown in reading order, not only the sections with items. This amends D-047's display rules only: no paragraph is collapsed to a grey count, and the word budget bounds the items' own text, not the context. D-047's eligibility filter and selection still decide which units are asked. The context is shown as converted, rough fragments included; the page says so in one line, and says that only the highlighted places need an answer and that "about 15 minutes" is for those, not for reading the whole report.
  2. Questions, choices, mark ids and values stay word for word. For a placement item the bubble leads to the other paragraph in the text and back, instead of printing both paragraphs again.
  3. The layout is one reusable asset that takes items anchored in a text, so the next operator page uses it rather than a new one.
  4. The reader now sees more context than in the retired page. No answer was ever saved on `placement-r313` or `placement-r313-b`, so no marks from two displays are mixed.
  5. New page name `placement-r313-c`. Both older OP-01 pages leave the list when it goes live; their files, registry and keys are kept in a snapshot.
- **Whose this is:** the ruling is the operator's; the choices are the planner's.
- **Unchanged:** D-023, D-034, D-043 item 5, D-046 item 3, D-047's filter, selection, items and thresholds (its display rules change as in the planner's choice 1), D-078 (OP-01 stays owed and blocks nothing).
- **Overturn:** the operator any item; the loop manager any of the planner's choices (D-031).

## D-080 — Operator review pages are built from the operator's shared `doc-review` template, not from a layout of our own; OP-01 moves onto it before it goes live (2026-12-12; the template rule is the operator's shared convention, its application to OP-01 the planner's)

- **Source:** the operator's global conventions for all projects gained a "Page format" rule on 2026-12-12: use the shared templates, do not invent new layouts, read the template's README and keep its design rules; document or text review uses `/work/reviewserver/templates/doc-review/` (first committed there at 10:32 UTC, fb092f9). Lane R313/A227 had started before that (launch script `.agent-runs/R313/launch-A227-claude.sh`, 09:46 UTC) on D-079 alone, and handed over at 10:21 UTC.
- **The operator's own confirmation (verbatim, 2026-12-12, passed by the loop manager):** "See. review server has now inbuilt templates. those should be used"
- **What it changes:** D-079 stands (the paper, the highlight in place, the margin bubble). How it is built changes: D-079's planner's choice 3 (a reusable layout asset of our own) is withdrawn, and so is AGENTS.md's "at most three lines on top, the rest in a closed fold". The template allows no explanation lines, legends or folds above the text; a caveat goes in `subtitle` or `meta`. AGENTS.md carries the rule.
- **Why PR #1218 was merged all the same:** it publishes nothing, it passed its review and audit, and the part that stays is there: the whole report as blocks, anchors by paragraph index and character span, the blind data view, the refusal to drop text. Its layout (`service/review_pages_assets/paper_margin.{html,js}`) breaks the template's rules (its own layout, side bars on whole paragraphs, lines above the text) and is not put live.
- **The planner's choices for OP-01 (D-031):**
  1. The next lane makes the page from the template with the same freeze, items, order, seed, blind mix, questions, choices and mark ids, and removes `paper_margin.*`. The template part of the file stays byte-equal to its source, only the JSON block is filled; what it lacks is reported, not patched in our copy.
  2. The main limits stay visible without a click, in `subtitle` or `meta`: the zones are from two LLM readers, the placement items are machine suggestions and many will be wrong, the text is rough as converted, 15 minutes covers the highlights only. The method notes of the old fold move to a separate page or the end of the document.
  3. A new D-023 audit is needed, since the display is new.
- **Unchanged:** D-023, D-034, D-043 item 5, D-046 item 3, D-047 as amended by D-079, D-078 (OP-01 stays owed and blocks nothing).
- **Overturn:** the operator any item; the loop manager any of the planner's choices (D-031).

## D-081 — Strategic round: the order stands; a job under a `cpu:N` lease caps its math threads at N (2026-12-12, planner, strategic round on the strong model, D-014; delegated, D-031)

- **Compared:** `docs/architecture.md` (goal, gates, phasing, risks) and this file against main at 1b31876. Phase 0 is open; no gate reads `passed` (G-01 run, "provisional detector" twice); G-05 has no run and its precursors read weak or not shown; no expert or operator judgment of content is on main except the FL-02 ruling (D-075). Three lanes run: MV-20 step 2 (A224), IA-03 in the browser (A226), OP-01 on the template (A228).
- **The order stands (D-078):** MV-20's reading first, then MV-21 or MV-22 or the pivot by its stop rule. It still gives the earliest real feedback: on every branch of MV-20, a hold, a second attempt or the pivot to paragraph zones as description, the first content the operator judges is OP-01's page (moves, zones and placement on one real report). So OP-01 on the template goes live as soon as A228 is merged and audited, ahead of any new row. Nothing is re-ranked.
- **The biggest risk the loop can reduce now:** nothing the analysis has produced has reached the operator's judgment, and the two things that would get it there are held up by tooling, not by research: OP-01 by its page format (D-079, D-080), MV-20's reading by a `read` that has computed for over three hours.
- **What was found on that `read` (pid 3137531, lane R313/A224; diagnosis by inference, no stack dump: ptrace is refused on this host):** MV-16's `read`, which made the same rival comparison with its EP-52 refit on other sentences, took 9 minutes under `OMP_NUM_THREADS=2` (`docs/discovery/moves-zones-run-r313.md`). This one was started with no cap: it runs 20 OpenBLAS threads, one per core, with no cap, on a box at load average 67, and uses 6 to 13 cores under a `cpu:8` lease that was asked for 20 minutes after it started. A planner's timing on this box at that load (3000 x 1024 matrix products): 34 a second with 1 thread, 35 with 8, 13 with 20. The uncapped pool is a measured part of the slowdown; whether it is all of it is not shown. The bootstrap of the agreement figures uses no threaded maths. The lane is not halted or restarted (carried lanes are never taken over); its queued gates and those of A226 and A228 wait behind the same `cpu` claims.
- **Rule:** a job under a `cpu:N` lease sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to N in its command, and the run note records the cap. AGENTS.md carries it. A different thread count can change the last bits of a float; a frozen rule that compares unrounded figures to a bar records the cap with its figures, and a figure is never recomputed with another cap to change a reading.
- **For MV-21 or a repair run:** the packet names the cap. If MV-20's `read` has to be started again (results.json is written only at its end, no request is sent, the log is not touched), the same command with the cap runs the same frozen code on the same inputs, and the record names the cap; whether to stop the running one is the loop manager's or the operator's, not the planner's.
- **Not planned:** a new analysis row beside MV-20 (its stop rule already fixes what follows each reading); a page for MV-22 before a "hold"; any change to PR #1220, a draft from outside the rounds (FL-02's page on the same template), which is not duplicated and is reconciled with A228 at review.
- **Whose this is:** the planner's (D-031). **Unchanged:** D-023, D-034, D-039, D-050, D-056, D-069, D-078 to D-080.
- **Overturn:** the operator any item; the loop manager any of the planner's choices (D-031).

## D-082 — SQ-06 asks two readers again, with the section's start hidden; it is a step 2 control, not a reading attempt (2026-12-12, planner, supervised round 8; delegated, D-031)

- **Observed:** SQ-05 read "sections open with moves of their own" on MV-20's stored labels (two LLM readers, 40 sections, no expert or operator judgment). Its D-023 audit passes and says that no stored label can tell the text from the readers' expectation, since every display showed the heading and the start. SQ-05's frozen rule names one new row for that question, and it needs new labels.
- **Decided:**
  1. Row SQ-06 (`docs/todo-09-corpus.md`) may ask for new sentence-move labels. D-078's stop rule bounds attempts to make sentence moves hold (MV-20, MV-21, one repair). By the planner's reading, SQ-06 does not ask that: its kappa compares a reader with itself between two displays, no reading of it touches MV-20's "hold", and it uses up neither MV-21 nor the repair.
  2. The readers are MV-20's deciding pair. D-078 item 4 covers MV-20 and MV-21; it is extended to SQ-06 alone: the local alias `c0.qwen4-35b-a3b-iq4` under a `gq` lease, and corpus text to DeepSeek, a trial model of D-019, with at most 600 attempts. MiniMax is not asked.
  3. MV-22's clause holds as a start condition: no request is sent if two or more of its answers are "No, mostly not". The run does not wait for answers not yet given.
- **Why not wait for MV-22:** the page is in the operator's queue after OP-01 and no date is known; step 1 sends nothing, and the run tells the project whether its only positive structure reading is worth showing.
- **Unchanged:** D-019, D-023, D-034, D-039, D-050, D-069, D-078 in all its items, D-081.
- **Overturn:** the operator any item; the loop manager any of them (D-031), best before step 2 starts.

## D-083 — A lane with a granted lease on `llm=c0.<model>` may load its model over an idle `c0.muse-glimmer` (2026-12-12, operator; passed by the loop manager, recorded by the planner in supervised round 1 after the restart)

- **Asked** (dashboard item `sq06-card-c0`): "Should lane A240 be allowed to replace the unleased muse-glimmer model on card c0 with qwen4 while it holds its lease?" (recommended yes; c0 only, never c2).
- **Ruled (operator, verbatim):** "As recommended", and: "Muse glimmer autoloads. no-one is using it".
- **What it changes:** a standing exception to the card rule "wait rather than evict" (D-062, D-064), for `c0.muse-glimmer` on card c0 only, and only while the lane holds a granted gq lease on `llm=c0.<model>`. Never c2, and never a model that another lease holds. Any other model on c0 is still waited for. The operator's dev-server conventions now say the same.
- **How it was applied to A240 (the planner's choice, D-031):** `experiments/move_openings.py` is frozen and its packet forbids the lane to load a model, so neither was changed. The planner loaded `c0.qwen4-35b-a3b-iq4` itself, under its own lease, with one one-token request that holds no corpus text and is not in the row's journal; the lane's own retry then finds its alias ready. Two loads: 20:13 UTC (lease ed66fce834), undone within seconds, and 20:14 UTC (lease 3024063c89), which was still ready 75 s later with c2 unchanged.
- **Why the first load was undone:** by the gateway's log and the autoloader's script (`oncall-wakeup.sh` in the gateway's deployment), muse-glimmer is woken after both 3090s have been under 5 % load for an hour. That hourly check most likely fell in the 35 s of the load (inferred from the order of the log lines; the autoloader's own log was not read). Work on either card resets the hour, so a running local pass should not be interrupted; a cloud pass longer than an hour can bring muse-glimmer back, and the alias is then loaded again the same way.
- **Not enough on its own for A240:** another project's queued lease on both 3090s (3af1bb00d2, `c0.gemma-26b`) was granted before the lane's next start at 20:23 UTC, so that start waits in the queue. If that project leaves `c0.gemma-26b` loaded after its lease ends, this ruling does not cover it: the lane waits until muse-glimmer is back or the card is free. Whether the exception should cover any model on c0 that no lease holds is the operator's, dashboard item `c0-unleased-any-model` (recommended: yes).
- **Unchanged:** D-069, D-078, D-082, and the frozen rule of SQ-06.
- **Overturn:** the operator the ruling; the loop manager the way it was applied (D-031).

## D-084 — The move notes are broadly right; next the missing categories, then cleaner boundaries; editor polish waits (2026-12-13, operator; passed by the loop manager, recorded by the planner in supervised round 1 after the restart)

- **Asked:** row MV-22's three questions on the page `moves-r313` (`docs/todo-09-corpus.md`).
- **Answer (the operator's words, verbatim, as passed by the loop manager):** "In general it is good and right. I think the boundaries between the highlighted segments may not be exactly perfect. and it propably is because of imperfect chunking and categorization, e.g. it could be whole text -> chapter -> paragraph -> some algorithmical sliding window of sentence groups. 2nd: I think the gaps and sentences allocated to 'other' reveals a gap in the available categories. What further categories we should have?: Hedging, ... ? I would also like to see colorization on the page for each different category to illustrate each group visually. If the template does not support it, I think we should update the template to support it. (you can contact the /reviewserver agent)"
- **What it settles (the planner's reading, after the loop manager's):**
  1. This is MV-22's verdict. It stands in for the three marks (one was saved, section 1 "Yes, mostly"); `mv22-answers` is closed. MV-20's reading now has one person's support: the operator, one reader, three short and cleanly converted sections, agreed sentences only, no blind control. It is a judgment of the page as a whole, not a count, and it opens no gate.
  2. MV-22's stop condition (two or three answers "No, mostly not") did not occur. The analysis is no longer blocked on the operator (D-056).
- **The order passed with it (the loop manager's words, shortened):** the category gap and the boundaries are analysis and come first (D-039, D-050), in that order; further editor polish is paused until one of them runs; lane A259 is finished, not stopped. Candidates to compare with: hedge (apart from qualify), cite or attribute, define, contrast or compare, motivate or gap, method or procedure, signpost or transition, example or illustrate, evaluate. The final set stays small and is decided by the data.
- **What the planner found on the category gap before freezing (counts of stored labels, no sentence read):** "other" is hardly used. Of MV-20's 926 sentences 17 got it from any of the three readers. All 14 unmarked sentences of the operator's page are unmarked because the two models differed. The local reader and DeepSeek differ on 268 of the 926 (one of them left unanswered by the local reader), most often describe against report (41) and describe against orient (27). So the gaps the operator saw are disagreements, which a missing category can cause and so can a blurred line between two existing ones. MV-23 tests the first and does not prove the second.
- **The planner's choices (D-031):** rows MV-23 (categories) and MV-24 (boundaries), frozen in `docs/todo-09-corpus.md` before any run. Neither is a reading attempt under D-078's stop rule: no reading of theirs touches MV-20's "hold", and they use up neither MV-21 nor the repair. MV-23 sends corpus text to the two trial models of D-019, as MV-20 did; D-078 item 4 is extended to it, and the operator or the loop manager may withdraw that before its step 2. A changed inventory is adopted only after a later row confirms it on fresh sections.
- **Colours:** the review-server session has agreed to add per-category colours and a legend to the shared template. `moves-r313` is rebuilt as an unchanged template copy (D-080): row MV-25. The ready message came through the loop manager the same morning (template commit dad784f), then a newer one, made at the operator's request: the legend is a strip under the top line that can be hidden (1ecd950, the one to use).
- **Whose this is:** the answer is the operator's; the order is the loop manager's; the readings, rows, bars and thresholds are the planner's.
- **Unchanged:** D-019, D-023, D-034, D-039, D-050, D-069, D-078 to D-083.
- **Overturn:** the operator any item; the loop manager any of the planner's choices (D-031).

## D-085 — Offline move notes come from a local language model, not from the probe on the stored vectors (2026-12-13, planner, supervised round 12; delegated, D-031)

- **Asked by:** MV-31's frozen rule. Its reading (4), audited: "the vectors carry part of these moves, not enough to stand in for a reader" (kappa 0.406 [0.378, 0.431] against moves two language models agree on, bar 0.50; no expert or operator judgment). The architecture left the roles of D-040's two instruments open.
- **Decision:** (1) where the product gives move notes offline (I9), the reader is a local language model; the one to confirm is MV-20's L, `c0.qwen4-35b-a3b-iq4`. (2) The linear probe on the stored BGE-M3 vectors gives no move label in the product, provisional ones included, and is not tried again for sentence moves.
- **Why L:** on MV-20's 40 sections it agrees with the two cloud readers at kappa 0.583 and 0.653, where they agree with each other at 0.680, and one request takes about 1 s. Its earlier reads, 0.30 and 0.38 (MV-18, MV-19), were on the display D-078 found faulty. Language models against each other; the one person who looked is the operator, on three short sections of sentences L and a cloud reader agreed on (D-084).
- **Holds only if:** MV-32 does not read "does not hold". This is a condition on item (1) only; item (2) rests on MV-31 and stands either way. Until MV-32 is read, nothing in the product is built on L.
- **What it does not say:** that the moves are right; that no probe could work (one encoder, one linear model); which computer the product runs on. Here the model runs partly on a 24 GB graphics card and partly in main memory (D-063), so a smaller machine is a question of its own.
- **Unchanged:** D-019, D-023, D-034, D-039, D-050, D-078, D-084. The fast layer keeps its other signals; whether the local model serves the fast or the slow layer stays open, and G-04 unchanged. "Offline" here means on the user's own machine (I9), not the corpus stage of the architecture's diagram.
- **Overturn:** the operator or the loop manager (D-031).

## D-086 — D-085 item (2) amended: the probe gives no label, with or without context; it may be tested once as a warning on the reader's label (2026-12-13, planner, after the strong-model evaluation of part 243 and its audit; delegated, D-031; the loop manager's concurrence is owed and has not been given, and it is a start condition of MV-34's lane)

- **Asked by:** the operator's request of part 243 (ways to raise precision at low compute) and the planner's note that two of its ideas touch D-085 item (2). Evaluation: `docs/discovery/live-labelling-evaluation-r313.md` (LLM-built; audited by one LLM auditor, PR #1317; language models' labels throughout, no expert or operator judgment).
- **This amends D-085; it is not a reading of it.** D-085 item (2) and MV-31's rule say the probe "is not tried again for sentence moves". Item 1 below extends that wording and item 2 narrows it. D-085's overturn clause names the operator or the loop manager, so the loop manager's concurrence is needed. It has not been given. Row MV-34's text is frozen now, before any label of MV-32 is opened; its lane does not start without that concurrence. If it is refused, items 1 and 2 and the architecture's added words are withdrawn by a new decision and MV-34 is not run.
- **Decided:**
  1. Item (2) is extended to every linear head on the stored BGE-M3 vectors that would give a move label, whatever columns it gets: the sentence's vector, its neighbours', a paragraph's or section's mean, place and length. None gives a move label in the product, provisional ones included, and none is tried for sentence moves. This includes a cascade in which the probe's label stands where the probe is confident. It is a choice on expected use (a guessed gain of 0.02 to 0.06 kappa, not measured; a head at MV-31's bar of 0.50 would agree on about 60 % of the easier sentences), not a finding that context fails. It is reopened only by a new decision.
  2. Item (2)'s "is not tried again for sentence moves" is narrowed in one respect: the probe's output may be tested once, by row MV-34, as a warning beside the reader's label, where the label shown is the reader's and the probe decides only whether it is shown as settled or unsettled. The test is on sections where no figure relating the probe to the local reader has been seen. If MV-34 does not read for it, the narrowing lapses and item (2) stands as written.
  3. Item (2) never covered a fine-tuned encoder, SetFit or another model that is not a linear head on the stored vectors. Such a model needs its own frozen row and is not started before the operator has said which machine the product runs on; its row says what it does while MV-33 is unread.
- **For the record:** MV-31 gave the probe no content of the neighbouring sentences, while the readers it was compared with saw the whole section. Its reading says nothing on whether context would help a probe.
- **Seen when deciding (post hoc, MV-20's 40 sections and MV-31's 3,063 sentences; labels of language models):** the probe reaches 0.90 agreement with the agreed move on 4.8 % of sentences; putting its label in place of the local reader's lowers agreement with both cloud readers at every share; the local reader gives the move both cloud readers agree on in 93.0 % of the sentences where the probe's top move is the same (315) and 67.5 % where it is not (366). The look behind these figures refitted the probe and applied it to sentence moves after D-085, before this decision. MV-34's G' on MV-20's sections is 0.098 (the auditor's).
- **Unchanged:** D-085 item (1) and its condition on MV-32; D-019, D-023, D-034, D-039, D-050, D-069, D-078, D-084. The architecture's line on distillation gains the words "it may serve as a warning on the reader's label if MV-34 reads for it (D-086)".
- **Overturn:** the operator or the loop manager (D-031).

## D-087 — The hardware is not a constraint: any models the design needs may be deployed, and training is allowed (2026-12-13, operator; passed by the loop manager, recorded by the planner in supervised round 16)

- **Asked:** the open item `target-machine` (D-085, "What it does not say"; D-086 item 3): "Can the product assume a 24 GB graphics card, or must it also run without one?"
- **Answer (the operator's words, verbatim, as passed by the loop manager):** "We can deploy any models needed".
- **Meaning, as passed with it:** the hardware is not a constraint. Whatever models the chosen design needs may be deployed: a local language model on a 24 GB card, a fine-tuned encoder, or both. The design is picked on precision and latency, not on fitting a smaller machine. Training a distilled or fine-tuned encoder (for example ModernBERT) is allowed. Local compute stays under `gq` leases (D-069).
- **What it settles:** `target-machine` is closed. The start condition in D-086 item 3 ("not started before the operator has said which machine the product runs on") is met. "Machine B" of `docs/discovery/live-labelling-evaluation-r313.md` (no usable GPU) is no longer a target, so no row is ranked by whether it fits one.
- **The planner's reading (D-031), the operator or the loop manager may overturn it:** training uses an environment of its own, outside `requirements.txt` and outside every checkout, so the runtime's pins and the gate stay as they are; the weights of a public model may be fetched once from its publisher, with revision and sha256 recorded; no corpus text, label or annotation leaves the machine for it (I9 unchanged).
- **Unchanged:** I9, D-019, D-023, D-034, D-069, D-081. It does not say that any model is right or that any design is chosen.
- **Overturn:** the operator.

## D-088 — After the operator's external research: a fine-tuned encoder that reads the whole section is tested next, on the stored labels (row MV-36); MV-33 stays first and unchanged; no merge of moves; a larger gold set waits for MV-33's reading (2026-12-13, planner, strategic round on the strong model, D-014, supervised round 16; on the operator's instruction to re-evaluate; delegated, D-031; strong-model review before merge, D-034)

- **Asked by:** the operator's research report (`docs/research/Live Rhetorical-Move Labelling on One Local Box_ Methods, Costs and Measurement.md`, committed as received, PR #1324) and the instruction passed with it: re-evaluate under D-034 with a strong-model review, then amend D-086 and rows MV-33 to MV-35 or add a row for a distilled section tagger; weigh the advice on merging moves and on the gold set's size; keep MV-32 and MV-33 going. D-087 is used. The evaluation is section 8 of `docs/discovery/live-labelling-evaluation-r313.md` (LLM-built).
- **What the research changes, and what it does not.** Its figures are other people's, on other data, mostly abstracts with a fixed order; none is a measurement of this project, and its own caveat expects "~70-80% accuracy" on a report scheme, "not 90%+". It changes two judgments of part 243's evaluation: (a) "a student is bounded by its teacher" was a guess, and the published work it cites reports students at or above a noisy teacher, which only person-made labels can show either way; (b) the guessed kappa of 0.50 to 0.60 for a fine-tuned encoder rested on nothing, while the gap it reports between a frozen-embedding tagger and an encoder fine-tuned on the sentences together (55.65 against 83.1 F1 on one benchmark) is the nearest published analogue of the gap between MV-31's probe and what was never tried here. It does not change that every figure of this project is agreement between language models (its own caveat: "only the human gold set reveals" shared errors).
- **Decided:**
  1. **The fine-tuned section tagger is the next candidate for the live labeller and gets its row now: MV-36.** One encoder reads a whole section and gives each sentence its move, trained on the two cloud readers' stored labels as soft targets, documents held out, on MV-31's population and folds, so its figure stands beside the probe's 0.406 and the local reader's. No request to any language model and no new label. In part 243's ranking idea 1 moves from fifth to second, behind the gold set.
  2. **D-086 item 3 is amended in one respect:** its start condition on the machine is met by D-087, and its sentence "its row says what it does while MV-33 is unread" is answered by MV-36: the run is scored against the models' labels only, every reading says so, and no product use follows from it before MV-33 is read. D-086 items 1 and 2 stand: no linear head on the stored vectors gives a label (the research's finding 2 points the same way), and MV-34 stays as frozen, with its start conditions.
  3. **MV-33 is not changed and stays first.** 152 blind choices price the line of work; the research's "about 100 predicted examples per class" (about 700 sentences for seven moves, by its estimate 6 to 10 hours of the expert; eight moves and `other` would need more) is the size for per-move precision, calibration and a training anchor, and is not asked before the first sitting is read: 15 marks have been owed on OP-01 for days. MV-33's marks become the first random evaluation slice of a larger gold set; whether and how it grows (by predicted move, with a training slice chosen where readers disagree and kept apart from the random slice) is a row frozen after MV-33's reading, and the request for the expert's hours is the operator's to grant then. Added to MV-33 before any mark exists: two figures beside, deciding nothing (below).
  4. **No move is merged.** On this project's own labels, calling report and describe one move changes kappa by +0.009 to +0.019 (MV-20's labels, seen when MV-27 was frozen), no other pair was merged on our labels, and a redrawn line between report, describe and conclude read "cannot tell at this size" (MV-27: 0.004, 95 % -0.047 to 0.061). The research's gain (0.65 or 0.71 to 0.75) came from collapsing a 15-category scheme; this inventory has eight, and the operator's own view (D-084) was that categories are missing, not that there are too many. An inventory change is the operator's (D-078, D-084). MV-36 and MV-33 report their figures also with report and describe as one move, so a later choice has numbers.
  5. **A kappa near 0.6 that "sits inside the human range" is not read as "the labels are right".** The cited figures are agreement between trained people with written guidelines; ours is between language models that can share an error. What it does change: a strict match rate of 0.80 against one blind marker may be out of reach for any reader, which MV-33's lenient rate already allows for; MV-33's bars are not moved.
  6. **The live design the research describes** (re-read only the edited section after a pause of 300 to 500 ms, cache by a hash of sentence and section, hysteresis, the local language model asked in the background only where the tagger is unsure) **is taken as the intended shape if MV-36 reads for the tagger and MV-33 does not read against the labels**; the architecture is not rewritten before that. MV-35 stays as frozen: it decides what an edit re-reads for the local reader, which remains the reader until then and the background reader after. MV-36 measures the tagger's time per section, on a GPU and on CPU, so "tens of milliseconds" becomes a figure of ours.
  7. **The sentence stays the unit** (the research's finding 7; MV-28 read the same way here).
  8. **Not taken up now, each needs its own frozen row:** reading the rest of the corpus for more labels (the research asks for 10,000 to 30,000 sentences; 4,153 are stored), label scoring with log-probabilities from the gateway, temperature scaling and a deferral threshold (they need the gold set), online learning from deferrals. MV-36's reading says which comes first.
- **Training (the planner's reading of D-087):** in an environment of its own outside `requirements.txt`; the public model's weights fetched once, revision and sha256 in the freeze; under a `gq` GPU lease; the gate and the runtime's pins unchanged.
- **Seen when deciding:** the research report in full; everything listed in section 3 of the evaluation; MV-27's and MV-31's records. Not seen: any fit of a fine-tuned encoder on this project's labels; any label of MV-32; any person-made label.
- **Unchanged:** D-085 item (1) and its condition on MV-32; D-086 items 1 and 2 and the owed concurrence for MV-34; D-019, D-023, D-034, D-039, D-050, D-069, D-078, D-084. The architecture's line on distillation gains the words "a fine-tuned encoder that reads the whole section is tested by row MV-36 (D-088)".
- **Overturn:** the operator or the loop manager (D-031).

## D-089 — A leased lane may replace any unleased model on card c0, and every lane unloads its llama-swap model when its run ends (2026-12-13, operator; passed by the loop manager, recorded by the planner in supervised round 1 after the restart)

- **Asked** (dashboard item `c0-unleased-any-model`, open since D-083): may a lane with a lease replace any model on card c0 that no lease holds, not only muse-glimmer? (recommended: yes).
- **Ruled (operator, verbatim, about 16:10 UTC):** (1) "Please unload". (2) "Please ensure models are unloaded after run is complete so model does not stay idle and confuse agents working on other projects that the gpu would still be reserved."
- **What it changes:** (1) D-083's exception covers any model on card c0 that no lease holds, while the lane holds a granted gq lease on `llm=c0.<model>`. Never c2, never a model a lease holds. (2) A lane that loads a llama-swap model unloads it when its run ends, fails or stops. The command and its lease are in AGENTS.md, "Local compute"; the assignment template has a line for it. The planner's reading (D-031): the model may stay between stages that follow each other at once, and where two leases share a model the last one unloads it, since a leased model is never taken away.
- **How it was applied first:** the loop manager unloaded the unleased `c0.gemma-26b` (idle 1 h 27 min).
- **MV-32 (R313/A277), the planner's choice (D-031):** its module is frozen and itself replaces only muse-glimmer, so the module and packet are not changed. Its lane was found alive at 16:09 UTC, asleep between two starts and so without a lease; it was not started a second time, because the row allows one smoke ever. If an unleased model stands on the card again, the planner unloads it under a lease of its own. The lane then started by itself at 16:16 UTC and finished its model stages at 16:23. The planner unloaded its model afterwards (lease 9bb89b5642), since the packet forbids the lane to.
- **Unchanged:** D-069, D-082 and the frozen rules of MV-32.
- **Overturn:** the operator the rulings; the loop manager the way they are applied (D-031).

## D-090 — The move categories become a candidate set of nine unambiguous roles, each kept only if it passes a bar; MV-33 stays first (2026-12-13, operator; proposed and passed by the loop manager, recorded by the planner in supervised round 3 after the restart)

- **Direction:** the operator said that categories must not be ambiguous (the loop manager's report, not a quotation). The loop manager proposed the set below; the operator answered, verbatim as passed, "roles look o.k.".
- **The candidate set:** set-up (was orient), describe, method (new), result (was report), explain, limit and counter (both split from qualify: limit is a condition, an exception or an assumption; counter is a contrast, an objection or a counterpoint), conclude, reference (was apparatus). *Support* is dropped as a role. Each role gets a one-line decision test.
- **A role stays only if,** on fresh sections, it is at least about 3 % of sentences, the two cloud models agree on it at kappa 0.6 or more, and it agrees with MV-33's blind marks. Otherwise it is merged or dropped.
- **The plan passed with it:** relabel about 900 fresh sentences with M and D under the new set, frozen under D-034; check each role against that bar; then retrain MV-36's encoder on the result. MV-33 scores both the old and the new set and stays first.
- **Open when this was given, settled the same day by D-091:** cross-cutting *marks*, zero or more per sentence.
- **What it changes:** D-088 item 4 ("No move is merged") and MV-27's closing decision that the inventory keeps its wording are superseded as far as this candidate set goes. It is a candidate: the eight moves stay the inventory until the roles have passed, MV-33's condition included.
- **On the record against it, so that nobody is surprised (labels of language models):** MV-23 tried *method* and eight other additions beside the eight moves and none entered; MV-27's redrawn line between report, describe and conclude showed no gain (0.004, 95 % -0.047 to 0.061). Neither tried this set.
- **The planner's choices (D-031):**
  1. Row **MV-38** is that relabelling; its decision tests, draw and the number behind "agrees with MV-33's blind marks" are the planner's.
  2. **MV-33's page is not changed.** Its marks are given in the eight old names, so they can check the new set only through a fixed crosswalk: they cannot tell method from describe or limit from counter, and a sentence marked *support* has no new role. The loop manager settled this as recommended the same evening (dashboard item `mv33-page-names`, closed): the page stays, since a change to a frozen blind page would cost its comparability; *method* against *describe* and *limit* against *counter* get their person check from a later slice of the gold set (D-088 item 3).
  3. **MV-37's step 2 is held** (about 3.4 million words to two cloud readers, for labels in the old set). Its step 1 is kept. It is taken up again, or replaced by a row in the new set, when the roles are settled.
  4. MV-36's run goes on: it is nearly done, sends no request, and is the figure a retrained encoder is compared with. The retraining gets its own frozen row after MV-36 and MV-38 are read; about 900 sentences are far fewer than the 4,153 MV-36 trains on, so that row says whether more labels are needed first.
- **Unchanged:** D-019, D-023, D-031, D-034, D-039, D-078, D-085, D-086 and its owed concurrence, D-088 items 1 to 3 and 5 to 8, D-089.
- **Overturn:** the operator the direction; the operator or the loop manager the planner's choices.

## D-091 — Marks beside the role: four labelled, one on trial, two derived later; MV-33 stays first (2026-12-13, operator; proposed and passed by the loop manager, recorded by the planner in supervised round 3 after the restart)

- **Approvals (the operator's words, verbatim as passed, two messages the same evening):** "Seems excellent", on the first proposal (*hedged*, *cites a source*, the derived *unsupported*, the display, the join with the epistemic layer); then "Yes, proceed", on the extended set below, which replaces the first where they differ. They complete D-090.
- **What was approved:**
  1. A mark is a yes or no for every sentence, independent of its role, any combination allowed. It must pass four tests: decidable from the sentence, with its neighbours at most; an editor would act on it; at least about 3 % of sentences; M and D agree at kappa 0.6 or more on fresh sections, and later against person marks.
  2. Labelled, first wave: *hedged* (signals uncertainty: may, likely, suggests); *boosted* (more certainty than usual: clearly, proves, undoubtedly, always); *cites a source* (attributed to another document, person or dataset); *quantified* (carries a number, measurement or range; mostly rule-based, so a rule is tested against the models).
  3. On trial: *evaluative* (judges rather than states: significant, poor, should). It is kept only if it passes the bar.
  4. Derived, not labelled, later rows: *unsupported*, a *result* or *conclude* sentence with no citation, no evidence nearby and no hedge (the genre-aware grounds flag, in line with D-075 and FL-02: an attributed claim in a report is not flagged); after it *overreach*, a boosted *conclude* sentence whose supporting results are hedged.
  5. Left out on purpose: passive voice, length and readability (rules, not this model); definition and forward reference (rare, covered by roles); novelty.
  6. Display: the role is the highlight's colour; the marks are small signs on the same sentence that can be hidden (for example a dotted underline for hedged, a small badge for cites).
  7. The marks are labelled in the same relabelling as the roles (D-090), what passed in the epistemic layer (certainty, attribution) is reused, and the encoder learns roles and marks in one pass.
- **What the epistemic layer brings (labels of language models; the planner's reading):** *reused*: the two readers, EP-45's question form with yes, no and unsure, and the stored probes for *hedged*, *attribution frame* and, beside *evaluative*, *prescriptive*; they passed on fresh sentences (EP-52: AUC 0.877, 0.907 and 0.948 against labels both readers agreed on). *Not carried over as a pass*: the readers agreed with each other there only at kappa 0.517 (hedged) and 0.561 (attribution), under the bar set now, on sentences chosen to hold no marker word; and the approved definitions differ from EP-45's. *Boosted* and *quantified* have no forerunner there. So all five are tested: row MV-39.
- **The planner's choices (D-031):** MV-39's wording, its rule for *quantified*, its bars where the direction names none; that it shares MV-38's sentences and lane, in requests of its own that show only a sentence and its neighbours; that the second test (an editor would act on it) is taken as settled by the operator's choice of the set and is measured by nothing here; that the signs on the page wait until roles and marks have passed, as a request to the owner of the shared template (D-080).
- **Owed, not frozen:** the rows for *unsupported* (after *hedged* and *cites a source* pass) and then *overreach* (which also needs *boosted*). "Evidence nearby" and "supporting results" need definitions, since *support* is gone as a role. Two earlier attempts to have a model judge grounds did not hold (FL-02, ruled "not really valid" on a report; FL-03, failed by one item, D-077). The new flag is a derived rule on the operator's approval and no rerun of FL-03, which stays closed.
- **Unchanged:** D-019, D-023, D-034, D-039 (the grounds flag stays second), D-075, D-077, D-080, D-090. No repair run of a dimension under D-029 is opened.
- **Overturn:** the operator the approvals; the operator or the loop manager the planner's choices.

## D-092 — Roles and marks are first discovered openly in the corpus, then tested, then edited by the operator; only then is a dedicated encoder trained (2026-12-13, operator; passed by the loop manager, recorded by the planner in supervised round 3 after the restart)

- **Direction (the operator's words, verbatim as passed, about 19:20 UTC):** "Initiate proper planning of this approach. we shall proceed with this prior training a dedicated model for this".
- **The approach, as passed with it:** (1) a sample of about 150 sections over all 7 subject areas, about 3,000 sentences, outside every development and main set already used, with room for a few of the operator's own documents if they arrive. (2) Open annotation by two models independently, the whole section in view: "What is this sentence doing for the reader?" and "What else is notable about how it's written?". Examples show the form of an answer only, from another kind of text; the current roles and marks are never shown. The local reader first, under `gq`, unloaded after the run; cloud models only where the corpus rules allow. (3) The free labels are clustered and merged into a candidate codebook: definition, one-line decision test, real examples, frequency. (4) It is compared with D-090's roles and D-091's marks: new, merged, split, dropped; the loop manager's candidates (recommend, sequence or timeline, causal claim, illustrate, assumption) are included even if discovery does not produce them. (5) The candidates are tested on fresh sentences against the bar: at least about 3 %, two readers at kappa 0.6 or more. (6) A page on the `doc-review` template for the operator, 30 to 45 minutes: the proposed scheme with real examples to edit, judged by the loop manager from a screenshot first. (7) Only then the final scheme is frozen, the sentences relabelled and the encoder trained.
- **What it changes:** D-090's nine roles and D-091's marks become candidates to compare with, not the set to label next. Rows MV-38 and MV-39, drafted and reviewed the same evening, wait; the planner keeps them as drafts and lets row MV-42 take over their tests, bars and limits (the direction leaves folding and order to the planner). Every retraining waits for MV-44's labels (its row is MV-46, D-093). MV-36's run goes on and is the baseline on the old categories. MV-33 stays first and unchanged.
- **The planner's choices (D-031):**
  1. Five rows, MV-40 to MV-44, in `docs/todo-09-corpus.md` (D-093 adds MV-45 and MV-46 and moves the training to the latter). MV-40 is frozen now; each later row is frozen, with a strong-model review (D-034), before the output it judges exists: MV-41 before MV-40's first request, MV-42 before MV-41's codebook is opened.
  2. **The sample is stretches of sections, not whole sections of the usual size.** Counted from text: unread usual sections are left in 11 documents only, and none in three of the seven areas. Unread long sections are left in 50. A long section is cut into stretches of about 20 sentences and the whole section stays in view.
  3. **The documents are split now** into a discovery half and a test half, since the smallest areas hold only about 400 to 600 unread sentences each. No test document is read before MV-42.
  4. **Both annotators are local:** `c0.qwen4-35b-a3b-iq4` (L) and `c0.gemma-26b`, of another family. So no text leaves the machine, the operator's own documents may join, and M and D have not helped to make the categories they judge in MV-42.
  5. MV-37's sections may be used: 14 are in the discovery draw and 16 in the test draw. MV-37's step 2 stays held; if it ever runs, it says which of its sections were read here.
- **Unchanged:** I9, D-019, D-023, D-034, D-039, D-069, D-078 to D-080, D-088 items 1 to 3 and 5 to 8, D-089.
- **Overturn:** the operator the direction; the operator or the loop manager the planner's choices.

## D-093 — One shared encoder with a head per task; published schemes as a cross-check; training data only from a closed, gated labelling pass (2026-12-13, operator; proposed and passed by the loop manager, recorded by the planner in supervised round 3 after the restart)

- **Approval (the operator's words, verbatim as passed, about 19:45 UTC):** "Agreed. as recommended.", on the loop manager's proposal below. It extends D-092.
- **A. Architecture:** one shared encoder of the ModernBERT class that reads the whole section in one pass, with a head of its own per task: one for the role and one yes/no head per mark. Each head is scored against its own bar and can be added, retrained or dropped without redoing the rest. *Quantified* is a rule, not a head. A separate model is used only where a test shows that it clearly beats the head (for example an off-the-shelf hedge detector). If tasks interfere in training they are weighted or split.
- **B. Prior work:** (1) published schemes are a cross-check at consolidation and never in the discovery prompt: Argumentative Zoning and CoreSC, PubMed-RCT and CSAbstruct, Swales' CARS moves, Hyland's metadiscourse, hedge detection (BioScope, CoNLL-2010), citation function and claim detection. For each published category that discovery did not produce, the record says why. (2) Off-the-shelf baselines are run where one fits, and no head is trained where a baseline already does well. (3) Public datasets may be extra training data within their licences.
- **C. Training data:** the open pass designs the scheme and is never training data. Training data comes from a closed pass under the frozen scheme, its gates fixed before any labelling: (1) a frozen prompt with definitions, one-line tests and 2 to 3 real examples per category from discovery; (2) two independent readers per sentence; (3) kappa at least 0.6 per role and mark, otherwise one revision of the definition, then merge or drop; (4) a disagreement rule fixed in advance (soft labels, or a third reader); (5) a person check, MV-33 and a later gold slice, at about 0.8 or better on the leading categories; (6) about 5 % relabelled, at least about 0.9 identical; (7) at least about 100 examples per category over several documents and areas, rare ones topped up; (8) train and test split by document, enforced in code; (9) an audit of the finished set, 100 random sentences read by a strong model with error notes per category, before training. The exact numbers are the planner's to refine when the rows are frozen.
- **Where it goes (the planner's, D-031):** B(1)'s list is made by the new row MV-45, blind to the open labels, and used in MV-41; B(2) is tested in MV-42 against the labels both readers agree on; C is MV-44, which becomes the labelling row alone; A and B(3) are the new row MV-46, the training. Seen when recording: at a share of 3 %, 100 examples need about 3,300 labelled sentences, so gate (7) sets the size of MV-44 more than anything else; MV-33's marks are in the old names and check only the roles that map to one (D-090 choice 2), so gate (5) needs the later gold slice, which asks for more of the operator's time (D-088 item 3).
- **Two cases, not one (the planner's reading):** where an existing model already does a task well, no head is trained for it (B2, tested in MV-42); where a head is trained, another model takes its place only if it clearly beats it (A, tested in MV-46).
- **Not decided here:** that a shared encoder learns these tasks; MV-36's reading is the first evidence, on the old roles alone. The architecture document is not changed before MV-46 is read.
- **Unchanged:** I9 (a public model or dataset is fetched, nothing of ours is sent), D-019, D-023, D-034, D-087, D-088 items 1 to 3 and 5 to 8, D-090 to D-092. MV-36 stays the baseline on the old scheme; MV-33 stays first.
- **Overturn:** the operator the approval; the operator or the loop manager the planner's choices.

## D-094 — At most 20 USD in all on the DeepSeek API for the discovery and labelling line (2026-12-13, operator; passed by the loop manager, recorded by the planner in supervised round 3 after the restart)

- **The operator's words, verbatim as passed, about 19:55 UTC:** "We have 20 usd budget for deepseek for cloud compute if we want to use it".
- **As passed with it:** a hard cap of 20 USD in all for this line of work (MV-40 onward). DeepSeek may be one of the two independent readers in open discovery and in the closed labelling, where the corpus rules allow cloud reading. Local first stays the rule for discovery. The cost of a row is estimated from token counts before it runs, the actual spend of each run is logged in its result, a running total is kept in the todo, and work stops before 20 USD.
- **How it is applied (the planner's, D-031):**
  1. A row that sends to DeepSeek states in its freeze the expected input and output tokens, the price per token read at the provider's own price page that day with the date, the estimate, and a spending cap of its own of 1.5 times the estimate. A price is never taken from memory.
  2. The module adds up the tokens the provider reports per reply, failed attempts included, and stops before a request that could pass the row's cap. Where a reply reports no tokens, they are counted from the text at a rate that errs high.
  3. The running total stands in `docs/todo.md` under the critical path and is updated when a run is taken over. No run starts whose cap would bring the total above 18 USD; the last 2 USD are kept for estimates that were wrong.
  4. The first use is MV-42 and MV-44, where D is one of the two readers. **MV-40 stays with two local models** of different families: D judges the categories in MV-42 and should not have helped to make them, and the operator's own documents can then take part. If `c0.gemma-26b` cannot be used, D takes its place in MV-40, on corpus text only, and MV-42 says that one of its judges also helped to discover.
- **Not covered:** MiniMax spend, for which no cap was given; rows before MV-40.
- **Unchanged:** D-019 (which cloud models, for trials), I9, D-069, D-092, D-093.
- **Overturn:** the operator the cap; the operator or the loop manager the planner's choices.

## D-095 — MV-40's smoke: the rule changed once after its first reply, then kept; a smoke's outcome shows the reply's shape without its words (2026-12-13, planner under D-031 and D-034; supervised rounds 6 and 8 after the restart, parts 258 and 259)

- **Why:** the smoke of annotator L under MV-40's first freeze gave 10 of 10 a-lines and 8 of 10 b-lines and stopped the run. The reply was not kept and until MV-42 is frozen nobody opens a reply's phrases but MV-41's module and its auditor.
- **Part 258 (recorded here after the fact):** the smoke stops on a cut reply, a prompt not taken whole, a missing a-line and a b-line that is doubled or in another form; absent or empty b-lines are counted and stop nothing; every line that does not parse is journaled by reason; a smoke without a reply may be sent once more. Decided after seeing 8 of 10; it loosens a check of form, no reading and no bar. Freezes made again (PR #1350, strong-model review).
- **Part 259:** the second smoke of L, under that freeze, gave the same counts: one b-line doubled, one absent. **The rule is not loosened a second time.** A further freeze adds only the *shape* of a smoke's reply to its outcome (row MV-40, point (d)): tags, counts and true/false, no word. What follows from each shape is written in the row before it is seen.
- **Bound by:** D-094 point 4 if an annotator is replaced or kept for a only; that step needs its own entry here.
- **Unchanged:** MV-40's prompt, draw, order, readings, bars and cap; D-031, D-034, D-064, D-092.
- **Overturn:** the operator or the loop manager.

## D-096 — MV-40: annotator L is replaced by `c0.qwen3.8-27b` after the third smoke's shape; L for a only is the fallback (2026-12-14, planner under D-031 and D-034; supervised round 12, a diagnosing round, part 261)

- **What the shape showed:** the third smoke of L (`c0.qwen4-35b-a3b-iq4`, lane A298, third freeze) did not pass: 10 of 10 a-lines, 8 of 10 b-lines, one b-line doubled, one absent. Its entries run `2a 2b 3a 2b 4a`: two `2b` lines that are not equal, the second where 3's b-line would stand, and no b-line for 3. No bracketed tag. Tags and true/false only; no reply was kept or read, and nobody judged anything.
- **The case:** (iii) of row MV-40's "Said before the shape is seen" (D-095), after (iv) and (ii) were ruled out by the shape: L's b-lines are not trusted by number.
- **Decided:** of the two ways (iii) names, the replacement first. The first annotator becomes N, `c0.qwen3.8-27b`: local, card c0, another family than E (`c0.gemma-26b`), neither MV-41's G nor MV-42's M or D. Only the alias changes; the smoke rule is not loosened and no reading, bar, prompt or cap changes. 3 attempts are carried as used.
- **Why not L for a only at once:** MV-40 asks what two models say of a and of b; with L for a only every b rests on one model, which changes what MV-41 is built from. That is taken only after one other model has been tried.
- **Said before N's smoke is seen:** N's smoke alone, then the planner decides from its shape. Passed: the rest of step 2 with N and E. Not passed by a b-line: no third model; a reviewed freeze keeps N for a only and E alone gives b, said in the row's title, in MV-41 and in the reading. Anything else: the planner decides and says why, D-094 point 4 open.
- **Known limit:** N is of L's family (Qwen), so a slip of the family would come back; one smoke shows whether it does on this job, not how often over the run. The run's own counts of lines that do not parse stay the measure.
- **How:** a reviewed freeze of MV-40 (its fourth) and of MV-41 (its fifth, since it pins MV-40's), strong-model review (D-014), lane R313/A299; no chat request before the merge.
- **Unchanged:** D-019, D-023, D-031, D-034, D-064, D-069, D-089, D-092, D-094, D-095.
- **Overturn:** the operator or the loop manager.

## D-097 — MV-40: the first annotator N is asked as `c0.qwen3.8-27b-hq`, the same model served with enough context (2026-12-14, planner under D-031 and D-034; supervised round 13, part 262)

- **Why:** D-096 put `c0.qwen3.8-27b` in L's place, and row MV-40 asks that N's context hold 24,225 tokens (the longest prompt, 7,841 by the old model's count, and an answer of up to 16,384). Lane A300 read 16,384 per slot and sent nothing. No smoke of N was seen when this was decided.
- **Decided:** the condition is kept; the alias becomes `c0.qwen3.8-27b-hq`. By the gateway's configuration: Qwen3.8-27B, card c0, 32,768 tokens for a request. The server is asked before the smoke.
- **What differs beside the context:** another server, a quantisation the configuration does not state (the first alias: Q4_K_XL), and thinking switched off by the gateway, where the first alias has low reasoning effort. So it is the same model in another serving, not the same annotator; D-096's "no third model" is counted as not used up by it; as neither was asked anything, no result is lost or chosen by this.
- **Not taken:** dropping the condition (an answer cut at the context's end would be caught only after it is sent); a smaller max_tokens (a setting of both annotators, frozen); a change to the gateway's configuration (shared with other projects, not ours).
- **Bound by:** D-096's "Said before N's smoke is seen", word for word; a smoke not passed by a b-line leads to N for a only, not to another alias or model.
- **Roles:** neither E, MV-41's G nor a judge of MV-42 (M, D). ZP-13's run and the public roles record name the `c2.` alias of the same server; they are other rows with other questions.
- **How:** a reviewed freeze of MV-40 (its fifth) and of MV-41 (its sixth), strong-model review (D-014), lane R313/A301; no chat request before the merge.
- **Unchanged:** D-019, D-023, D-031, D-034, D-064, D-069, D-089, D-092, D-094, D-095, D-096 but for the alias.
- **Overturn:** the operator or the loop manager.

## D-098 — MV-40: the format is fixed, not the model: JSON answers keyed by sentence, missing ones sent again by number; DeepSeek is the second reader now; no further freeze after a failed local smoke (2026-12-14, operator; assessed and passed by the loop manager, recorded by the planner in supervised round 14, part 263)

- **The operator's words, verbatim as passed, about 05:20 UTC:** "As recommended". What was recommended, as passed: MV-40 gave no open answer in about nine hours, through three failed smokes and a context limit; the failure is one of format, not of science. (1) Fix the format and not the model: structured output keyed by sentence, fewer sentences a request or both, so that a wrong number, a doubled or a missing line cannot occur or is caught and sent again by its number; questions, sample, independence of the readers and the anchoring rules stay; a minimal freeze, reviewed once. (2) DeepSeek now, as the second and independent reader, under D-094's cap, estimated first and logged. (3) If the next local smoke fails, the fallback already decided and no further freeze cycle. Aim: open answers today.
- **How it is applied (the planner's, D-031):** row MV-40, "The protocol of D-098" (part 263), written before any request under it.
  1. One freeze holds three readers: L, `c0.qwen3.8-27b-hq` (D-097); D, DeepSeek (`deepseek-flash`, thinking off); E, `c0.gemma-26b`, only as the fallback. What happens after each outcome of a smoke is in the freeze, so no outcome needs a new one.
  2. D waits for no local smoke and no card.
  3. A slip in single entries no longer fails a smoke: entries are sent again by number, three tries in all.
- **Replaces:** D-094 point 4 for MV-40 ("stays with two local models"); the planner's choice 4 of D-092 (both annotators local, no text leaves the machine, D has not helped to make the categories it judges), for corpus text in MV-40. That corpus text goes to DeepSeek, and that its answers are kept in the private journal, rests on the operator's D-094 and on this direction, which go further than D-019's exception for trials. Also replaced: the smoke rule of D-095 and the cases of D-096 and D-097 "said before N's smoke is seen", since the line format they speak of is gone. No smoke of N was seen when this was written.
- **What it costs, said now:** D is also a judge in MV-42 and helps to make what it judges there; MV-42 says so in its freeze and its reading. The operator's own documents are read by the local reader alone, never by D.
- **Lane A301** (the alias alone, D-097) was at work when this came. It ends by itself; its PR is closed unmerged, since the freeze of D-098 replaces its own.
- **Found the same day, for MV-41:** G, `c0.granite-4.1-30b`, is served with 16,384 tokens per slot in 2 slots (read from the server under a lease, 05:07 UTC; no chat request). MV-41's full-size SORT prompt alone has about 15,400 words, so it does not fit with an answer. MV-41 also has to take its readers from MV-40's result instead of the fixed pair L and E. Both are mended in one reviewed freeze of MV-41, before its first request and before any phrase is opened; MV-40 does not wait for it.
- **Owed, not done here:** MV-41's and MV-42's rows still speak of the readers L and E; MV-41's repair takes the readers and "b from one reader" from MV-40's result, and MV-42 gets its statement on D, each before its own first request.
- **Unchanged:** D-019, D-023, D-031, D-034, D-064, D-069, D-089, D-092 but for choice 4, D-093, D-094 but for point 4.
- **Overturn:** the operator; the loop manager the planner's choices.

## D-099 — MV-41 repaired before its first request: SORT in parts, MERGE bounded, JSON replies, readers from MV-40's result, a second maker, no further freeze after a smoke (2026-12-14, planner under D-031 and D-034; supervised round 15, part 264)

- **Asked:** D-098 left owed that MV-41's maker `c0.granite-4.1-30b` is served with 16,384 tokens a request, too few for the SORT prompt, and that MV-41 takes its readers and "b from one reader" from MV-40's result.
- **Decided:** row MV-41, "The repair before the first request". The maker stays and its requests shrink: SORT judges each group by itself and is cut into parts; MERGE must see all groups and shows fewer phrases of each where it would not fit. The replies become JSON; in SORT and PLACE each entry is checked by number and first words, in MERGE the group numbers only for being shown, doubled or missing (step D places every phrase afresh). `c0.gemma-26b` (65,536 tokens, read 2026-12-14) makes the codebook only if the first maker fails its smoke and it was not itself a reader of MV-40. What follows every smoke is in the freeze.
- **Why not `c0.gemma-26b` at once, whose context holds everything:** it is MV-40's fallback reader, and a maker should not merge its own phrases; whether it is called is known only after MV-40's smokes.
- **Why JSON, which D-098 ordered for MV-40 only:** the same failure, a line under a wrong number, would here move a phrase to a wrong category unseen. It is changed now, before a request, so that it costs no further cycle.
- **Cost, said now:** where phrases are long, MERGE sees fewer than 12 of a group; the number is in the result.
- **MV-42** states that D, if it was a reader in MV-40, also helped to find what it judges.
- **Changed in D-092:** choice 1 as far as it has MV-41 frozen before MV-40's first request. The text of the repair is merged before that request under D-098; the freeze may follow it, made by a lane that opens no journal and no result of MV-40.
- **Unchanged:** D-019, D-023, D-031, D-034, D-064, D-069, D-089, otherwise D-092 to D-094 as D-098 leaves them, D-098; every bar and reading of MV-41 and MV-42.
- **Overturn:** the operator or the loop manager.

## D-100 — A person's marks are a touchpoint at about 60 % certainty, not ground truth (2026-12-14, operator; passed with its consequences by the loop manager, worked out by the planner in supervised round 16, part 266)

- **The operator's words, verbatim as passed, about 07:05 UTC:** "I am afraid that a human judge is also unreliable in this kind of review. we should not take the human judge responses as ground truth. Rather calibration with 60% or so certainty. A touchpoint."
- **Consequences, as passed:** (1) MV-33's readings and gate (5) of D-093 C are recast: person agreement is read beside model agreement, with the person's own expected noise stated (published agreement between trained people on schemes of this kind: kappa 0.55 to 0.71, D-088). No bar treats the person as truth, and a gap between model and person within that noise is no failure. (2) A sentence on which the person and both models disagree is a sign of an ambiguous sentence, a candidate for a definition fix, and no model error. (3) Where useful, the person's marks enter as one more soft vote of weight about 0.6, never as an override. Frozen rows change by a reviewed note only; MV-33's page and its questions stay.
- **What 60 % does to the old bars (the planner's arithmetic, not a measurement; "right about 6 times in 10" is the planner's reading of "60% or so certainty"):** a reader that is always right then agrees with the person's one choice on about 0.60 of the sentences, one that is right 8 times in 10 on about 0.49. On the strict rate, bars of 0.70 or 0.80 would fail a perfect reader. On the lenient rate of MV-33's step 2 the arithmetic gives no figure, since the same person judges "would also fit". The bars decide nothing any more by the operator's ruling, not by this arithmetic.
- **The two figures of noise do not say the same:** a kappa of 0.55 to 0.71 between two people fits people who are each right about 8 to 9 times in 10 (a rough calculation with independent errors); the operator's 60 % is lower. MV-33's cut uses the operator's figure; the published range is printed for comparison only.
- **How it is applied (the planner's, D-031):**
  1. **MV-33:** all its figures are computed as frozen. Its five readings are printed beside, marked "under the bars before D-100", and decide nothing. The note in the row says what is read instead.
  2. **Gate (5) of D-093 C** becomes: person agreement on the leading categories is reported beside the two readers' agreement with each other, with the person's noise; a category on which it falls below what that noise explains goes to the one revision of its definition that gate (3) allows. It stops no labelling and drops no category by itself.
  3. **Soft vote:** a later row may use it, says so in its freeze, and scores nothing on a sentence whose person vote it trained on.
  4. **Later person slices** (D-088 item 3) are sized and read as touchpoints. **MV-42's person check** is reported as one: "does not agree with the person's marks" holds no role back by itself.
  5. Statements in rows MV-34 to MV-37 that only MV-33's marks can show which reader is right, or that they are "the only cure", are read with this decision: the marks can show a large fault, not who is right on a sentence.
- **What nothing here gives:** a measured reliability of this person. 60 % is the operator's estimate; a second marking of the same sentences would measure it, and is not asked for.
- **Changed:** D-093 C(5); D-090's condition that a role agrees with MV-33's marks, which is reported and no longer merges or drops one; D-088 as far as it calls the person's marks gold or lets a reading hang on them; the bars and "Leads to" of MV-33. **Unchanged:** D-023, D-034, D-039, D-079, D-080, the other gates of D-093; the `[H]` decisions, which are the operator's choices about the product and scheme and no measurements; the architecture's gates, G-02 (blind preference) and G-08 (the expert) among them: this decision is about marks that put sentences into categories.
- **Overturn:** the operator; the loop manager the planner's choices.

## D-101 — Idle cards get work that does not wait for the new scheme: MV-37's local half is released, rows MV-47 and MV-48 are opened (2026-12-14, planner under D-031, on the operator's question; supervised round 17, part 268)

- **The operator's words, verbatim as passed, 07:45 UTC:** "Why there is no run ongoing, there is free compute (rtx 3090's)? would we not benefit?" With it came four candidates in the loop manager's order: MV-41 as soon as MV-40 is checked, ready public models, MV-37, a wider search for MV-36; rows already frozen first.
- **Why the cards stood idle:** one analysis lane was planned at a time, and its last hours need no card. D-090 choice 3 and the close of MV-36 ("no row retrains on it") kept the old-scheme work back.
- **Decided:**
  1. **MV-37, local half only, now** (lane R313/A306): frozen and merged already. This amends the planner's own D-090 choice 3. Its labels are of the old moves; what outlives the scheme is whether notes survive a reload and how the reader does on long sections. The cloud half (about 3.4 million words) stays held, so no reading yet. It also departs from the planner's D-092 choice 3 for one reader: L reads, under the old inventory, whole documents that hold sections of MV-40's test half (16 of MV-37's sections are in that draw, 14 in the discovery draw; D-092 choice 5). No label of these passes is opened, counted or used by any row before MV-42 is read; MV-42's readers are M and D, which read none of it.
  2. **MV-47**, a wider search for MV-36's encoder on the same folds. This amends the planner's closing decision under MV-36 for this one row: it adds no label, and its use is MV-46's grid and the stalled-start rule, beside a fairer old-scheme baseline.
  3. **MV-48**, ready public models against the stored labels, without touching MV-42's own choice of baselines.
  4. MV-41 has card c0 before any of these; the two rows use the other card (GPU 0, c2) only under a granted lease.
- **Not done:** no freeze or review is skipped to fill a card. The second card is idle until MV-47 or MV-48 is reviewed.
- **A slip, for the record:** at this round's takeoff the planner printed five lines of section 1 and the section headings of `docs/research/prior-schemes-r313.md`, which it is to leave closed until MV-42 is frozen: names of published schemes, two category names and agreement figures between people, no definition. MV-41's packet was already written and is unchanged, and the planner chooses nothing in MV-41. The judges of MV-41's step F are other sessions. A ruling MV-41 needs in this round goes to the loop manager.
- **Unchanged:** D-019, D-023, D-034, D-069, D-089, D-092 but its choices 3 and 5 as said in item 1, D-093, D-094, D-099.
- **Overturn:** the operator or the loop manager.

## D-102 — The queue is kept stocked and decides what runs next (2026-12-14, operator; passed with its points by the loop manager, recorded by the planner in supervised round 17, part 268)

- **The operator's words, verbatim as passed, about 07:50 UTC:** "We should have stuff in queue all the time and the queue should handle what runs next."
- **Standing rule for every round, as passed with it:**
  1. At any time at least one job of this project is queued or running for each kind of resource we can use (card c0, card c2 or another free 3090, cpu), whenever runnable work that is already frozen exists.
  2. A job is submitted as soon as its inputs exist, with `gq run` and an honest estimate, and does not wait for a planner's turn. The priority and arrival order of `gq` decide what runs next.
  3. Dependent steps are chained: a script on the lane's side waits for its input and then queues itself, so that a finished job is followed by the next without a round boundary.
  4. Freezes and reviews are done ahead, for the next two or three runs, so that the queue does not run dry for want of a frozen row.
  5. Every job still unloads its llama-swap model when done and never runs outside a lease (D-069, D-089).
  6. "Queue empty for embed-write" is reported in the news as an issue if it happens.
- **How it is applied (the planner's, D-031):** an input is *there* when the rule of its row says so: where a review, a merge or a D-023 audit comes first, the chained script waits for that on origin/main, and for nothing less. A chained lane is assigned in the ledger and named in `HANDOFF.md` like any other. `templates/assignment.md` asks for the trigger, the claim and what follows. D-101 item 4 (MV-41 before the others on c0) gives way to the queue's order; an MV-37 pass that has to wait, waits there.
- **Unchanged:** D-019, D-023, D-034, D-069, D-081, D-089, D-094.
- **Overturn:** the operator.

## D-103 — A model on another card does not stop a run on c0; the frozen modules are started through a launcher (2026-12-14, the loop manager's instruction; worked out by the planner in supervised round 17, part 268)

- **Asked by the loop manager, as passed:** a run that holds a granted `llm=c0.<model>` lease checks only what is loaded on card c0; a MinerU model on another card is no conflict and must not stop the run; loosened as a small reviewed fix.
- **What happened:** MV-37's first pass stopped at 07:51 UTC after 228 of 879 jobs, because `a2.mineru`, another project's model on GPU 2, was loaded. The modules of MV-37 and MV-41 read a card only from names that begin with `c` and a number, and wait for a model "that names no card".
- **Decided:** `experiments/card_rule.py` starts either module with the wider reading: `c` or `a` and a number before the first dot name a card, so `a2.` is not c0, and `qwen3.8-…` names none. The run still waits for a leased model on c0, for a model whose name gives no card, and for its own model while it is neither ready nor gone.
- **Why a launcher and not the modules:** MV-40's freeze pins MV-37's module and MV-41 reads MV-40 only under that freeze, so a change there would have stopped MV-41. No file an earlier freeze pins is changed, no freeze is made again, and MV-37's journal goes on. This does step around what the freezes say of the card rule, openly and for that rule alone: it decides when a request may be sent, and touches no prompt, setting, count or figure. Each run's record says that it was started so, its lane keeps the launcher's line in the log, and the D-023 audit checks it, since the journal cannot show it.
- **Later modules** (MV-42's among them) take this reading (`[ac]` and a number, nothing wider) into their own code at their freeze.
- **Unchanged:** D-069, D-089, D-099.
- **Overturn:** the loop manager or the operator.

## D-104 — MV-41 gets a second attempt at MERGE, its reply keyed by group; then `c0.gemma-26b`, then DeepSeek, and no further cycle (2026-12-14, the loop manager's ruling on the planner's recommendation; recorded in supervised round 18, part 270)

- **What happened:** MV-41's first run ended in its reading (1), "the phrases cannot be sorted by this model" (PR #1373; D-023 audit passes with notes, 90 values recomputed, 0 differ). In the first try `c0.granite-4.1-30b` gave 36 kinds for 36 groups; in the second and third it put 0.861 and 0.278 of the groups in two kinds or in none, where 0.10 was allowed. SORT was readable. The audit points to the reply's form together with this model: lists of group numbers per kind let a group stand in two lists. Which of the two is at fault was not tested.
- **The ruling, verbatim as passed:** "yes, as recommended (standing practice, and in line with the operator's D-098 'fix the format, not the model'). Repair MV-41 with a reply keyed by group, so each of the 36 groups maps to exactly one category and a doubled assignment is structurally impossible or caught and resent. If that fails, run gemma-26b once on c0 under a lease, unloading after. If that fails too, use DeepSeek within the D-094 cap rather than another cycle. Keep any re-freeze minimal, with one review, and queue the run in gq as soon as it's merged."
- **How it is applied (the planner's, D-031):**
  1. One new module and one freeze hold all three makers and what follows each outcome (lane R313/A314); the run lane A315 waits for the record on main and then queues itself (D-102).
  2. Only MERGE moves to the second or third maker. SORT's outcome stands, and PLACE and step F stay with the first model, whose smoke of them passed. This changes "one maker does the whole row" in D-099's repair; the result names the maker of each step. It also changes D-099 in this: `c0.gemma-26b` is asked after a failed run, not only after a failed smoke; MERGE's reply changes form; one new freeze follows the run; and DeepSeek, a reader of MV-40, may be the maker, with the cost stated below.
  3. DeepSeek as a maker sees only phrases that come from corpus text, none from the operator's own documents. Its estimate and the row's own cap stand in the freeze (D-094).
  4. Grouping, questions, limits, bars, tries and readings stay. The first reading (1) stays on record; a later one says that it is the second attempt and that the form was changed after counts of the first were seen.
- **What it costs, said now:** if DeepSeek merges, it wrote part of the phrases (reader D of MV-40), made the categories from them, and judges them in MV-42. The codebook and its test are then not independent, and MV-42 has to say so.
- **Ratified by the planner:** the first run's lane went on although MV-40's page did not state the hash of its results as the packet assumed; the row's 12 characters and lane A304's result agreed, and the audit hashed the file itself.
- **Unchanged:** D-019, D-023, D-034, D-069, D-089, D-092 to D-094, otherwise D-099, D-103.
- **Overturn:** the loop manager or the operator.

## D-105 — D-102 put into practice: two frozen runs ready per card, filler jobs at low priority, and a check before a round ends (2026-12-14, operator; supervised round 18, part 270)

- **The operator's words, verbatim as passed, 09:20 UTC:** "Nothing queued, resources free. We should have stuff in queue all the time and the queue should handle what runs next."
- **Passed with it:** (1) queue something runnable on c0 at once; (2) keep at least 2 already frozen runs per card ready to queue, and freeze the next rows before the current run ends; preferred is work that does not depend on the new scheme and is always useful: a wider encoder search, extra seeds or folds for frozen rows, MV-37's remaining reports, local reads of further discovery sections, MV-41's repair; (3) a supervisor-side check each round: if `gq` shows no lease of ours queued or granted on c0 or c2 while frozen work exists, "queue empty" is posted as an issue and fixed before the round ends.
- **Why D-102 did not hold:** MV-41's run was booked for 2 h 45 min on c0 and stopped by its own rule within minutes, and nothing else frozen could run there. The planner had frozen ahead along one line only, so one early stop emptied the card.
- **How it is applied (the planner's, D-031):**
  1. **Filler:** more seeds of MV-36's final encoder as that row froze them (lanes A316 on c0, A320 on the second 3090), with `gq run -p -5` and `-p -10`, so that every row's run (priority 0) goes ahead of those still waiting. They are training only: no test fold is opened and no figure is made until a row that reads them is frozen and reviewed.
  2. **Frozen ahead:** lane A317 freezes MV-49 (how far a seed moves the encoder) and MV-50 (how many labelled documents it needs); lane A318 freezes MV-51 (the local reader on sections no row has read and no later test may need). Each still gets its review and merge before it runs. Today no card has two frozen runs ready yet; these lanes close that gap. MV-51 extends the departure of D-101 item 1 from D-092 choices 3 and 5 to further sections: its freeze leaves out every section that MV-40's draws, MV-42's tests or MV-44 hold or may draw on, and its labels stay closed until MV-42 is read.
  3. **The check:** lane A319 builds it into `round_supervisor.py complete`. Until it is merged the planner makes it by hand before ending a round.
- **Unchanged:** D-019, D-023, D-034, D-069, D-081, D-089, D-101 item 1 (labels of the old moves stay closed until MV-42 is read), D-102.
- **Overturn:** the operator; the loop manager the planner's choices.

## D-106 — Strategic round: the order stands; the steps between MV-41's seal and the operator's edit are prepared ahead (2026-12-14, planner, strategic round on the strong model, D-014, supervised round 20, part 273; delegated, D-031)

- **Compared:** `docs/architecture.md` (goal, gates, phasing, risks) and this file against main at b3ae7eb. Phase 0 is open; no gate reads `passed` (G-01 run, "provisional detector" twice; G-02 paused, D-039; G-05 no run). The tracker counts 145 of 431 tasks done. Every figure on moves is still agreement between language models; the one judgment of a person asked for, MV-33's marks, is owed by the operator and is a touchpoint since D-100. Eight lanes run and none has reported: MV-41's second attempt (A315), MV-49 and MV-50 (A321), MV-51 (A322), MV-54's freeze in repair (A324) and its run (A327), the fits of MV-52 and MV-53 (A326), seeds (A316, A320).
- **The order stands (D-092):** MV-33 unchanged; MV-41, MV-42, MV-43, MV-44, MV-46. It still gives the earliest real feedback: the next content the operator judges is the proposed scheme on MV-43's page, and nothing reaches the editor under the new scheme before it. Nothing is re-ranked.
- **The biggest risk the loop can reduce now:** the way from MV-41's seal to the operator is five serial steps (the seal's merge, MV-42's freeze, step F, MV-42's run and audit, MV-43's page), and each has so far waited for a planner's round, while today's reviews went mostly to rows that keep the cards busy on the old moves (MV-47 to MV-54: the same 48 documents read at least seven times, LLM-built labels). The cards are full and the line the goal hangs on advances one step a round.
- **Planned against it, this round:**
  1. **Lane A328:** the two changes row MV-41 names for MV-42 (`_mv41` gives the keyed module, `_reused` pins it), made and tested now on invented data; no freeze.
  2. **Lane A330, chained (D-102):** waits for A328's merge and for the seal's hashes on origin/main, then freezes MV-42 by itself. If A315 reports without a seal it writes a blocked result and ends.
  3. **Lane A329:** MV-43's page builder on the shared `doc-review` template, on invented roles and text only (D-079, D-080), so that after MV-42's audit the page needs its inputs and the row's freeze, not a build. It fixes nothing of that freeze and shows the operator nothing.
- **Review order from now:** a PR on the line MV-41 to MV-44 is reviewed and merged before any PR of a stock row, whenever both wait.
- **Raised as `D-106-stock-rows` and ruled the same round, see D-107:** the planner had recommended that a 3090 may stand idle when only old-scheme rows could fill it; that was refused.
- **If MV-41 seals nothing after its three makers (D-104, "no further cycle"):** the planner brings the loop manager one recommendation in that round: MV-42 runs on D-090's nine roles and D-091's marks alone, as the held drafts MV-38 and MV-39 had it. Not decided now.
- **Not planned:** a new stock row; any editor lane ahead of the analysis (D-050: A329 is the one operator-facing lane); a change to MV-33.
- **Whose this is:** the planner's (D-031). **Unchanged:** D-019, D-023, D-034, D-039, D-069, D-079, D-080, D-089, D-092 to D-094, D-100, D-102 to D-105.
- **Overturn:** the operator any item; the loop manager any of the planner's choices (D-031).

## D-107 — After MV-54 no old-scheme row is frozen only as filler; the cards are filled with work that feeds the new scheme line; no card idles by choice (2026-12-14, the loop manager's ruling on `D-106-stock-rows`; recorded by the planner in supervised round 20, part 273)

- **The ruling, as passed:** "no, not as recommended." The operator ruled twice today (D-102, D-105) that the queue is kept stocked, and a 3090 idling for hours goes against that. The concern is valid: low-value old-scheme filler is not the point. So after MV-54 old-scheme rows are no longer frozen only as filler, and the cards are filled with work that feeds the new scheme line. Examples given: (1) open annotation of a further sample of sections, an extension of MV-40 under the same frozen protocol, to widen discovery and test the codebook's stability; (2) the model reads of MV-42 and MV-43 prepared ahead, so that they queue the moment their inputs exist; (3) the infrastructure of the closed-labelling dry run (D-093 C) on the frozen prompt format, with no scheme decision; (4) the encoder's inference-speed benchmarks for the live editor (latency per section, CPU and GPU). "Freeze the cheapest of these now." Only if none can be frozen in time may a card idle, and then "queue empty" is posted with the reason (D-105).
- **How it is applied (the planner's, D-031):**
  1. **Now, the cheapest: (4).** New row MV-55, the speed of MV-36's encoder per section on a 3090, an A2000 and the CPU, drafted and frozen by lane A331; run lane A332 waits for its record on main and queues itself (D-102). It needs no label, no scheme and no request, and its answer is needed for the editor whatever the scheme becomes.
  2. **Next freezes, in this order as their inputs allow:** (2) is under way for MV-42 (lanes A328, A330); (1) the extension of MV-40 is drafted in the next round, with care that it draws no section MV-42's tests or MV-44 may need (D-092 choice 5) and that its DeepSeek half stays under D-094; then (3).
  3. The seeds already queued (A316, A320) and the frozen rows MV-49 to MV-54 run to their end; nothing is withdrawn.
- **Changed:** D-105 item 2's list of preferred filler ("a wider encoder search, extra seeds or folds for frozen rows"), as far as it names old-scheme rows; D-106's raised item. **Unchanged:** D-023, D-034, D-069, D-089, D-092 to D-094, D-102, D-105 otherwise.
- **Overturn:** the operator or the loop manager.

## D-108 — Autonomous loop and executor lanes may run on `agy` while Claude and Codex are at their limits (2026-12-14, operator ruling)

- **Context:** Claude hit its weekly usage limit until `2026-12-18 14:02 UTC` and Codex is unavailable until `2026-12-19` (D-008). `scripts/round_supervisor.py` previously supported only `--kind claude`.
- **Ruling:** Add an `agy` runner mode (`[supervisor] runner = "agy"`, CLI `--runner agy`) to `scripts/round_supervisor.py` using `herdr agent start ... --kind agy`, `agy` brain transcript activity tracking (`~/.gemini/antigravity-cli/brain/<session>/.system_generated/logs/*.jsonl`), and `agy -p --mode auto --dangerously-skip-permissions -- "<task>"` for executor lanes. Set `runner = "agy"` and `strong_model = "gemini-4-neon-high"` in `.agent/config.toml` and start the autonomous loop on `agy`.
- **Changed:** D-001 / D-008 / D-014 for the period while Claude and Codex are unavailable: planning, review, merge and executor lanes run on `agy`, with `gemini-4-neon-high` as the strong model for diagnosing/strategic rounds and high-risk reviews.
- **Unchanged:** D-002 / D-010 (merge authority and `merge_guard.py`), D-023, D-069, D-079, D-080, D-089, D-102, D-107, and all Claude defaults when `runner = "claude"`.
- **Overturn:** the operator, by switching `[supervisor] runner` back to `"claude"` (and restoring `strong_model`) in `.agent/config.toml`.

## D-109 — Strong-model sessions required by frozen experiment rows run on `agy` (`gemini-4-neon-high`) with strict tool-denial isolation while D-108 is active (2026-12-15, delegated D-031, applying D-108; supervised round 33, part 281)

- **Context:** In MV-42 step 2 (`R313/A338`), `smoke M/D` (2 reqs each), `label D --set 1` (cumulative 942 requests including 2 smoke requests, 0 retries, `deepseek-flash`, 0.4533738 USD cumulative including 0.0006441 USD smoke), `label M --set 1` (cumulative 1,098 requests including 2 smoke requests, 2 retries, `MiniMax-M3`), and `revise briefs` (lease `bdb3182c2e`, `cpu:4`, exit 0) completed cleanly and produced 9 revision briefs (`role-1`, `role-4`, `role-5`, `role-6`, `role-8`, `role-10`, `role-11`, `role-12`, `mark-2`; 20 split sentences each; 11,272 bytes for `mark-2`, 209,228–294,591 bytes for the 8 roles). `prompts/A338.md` (written before D-108) specified `claude -p --model fable` with tools disabled, which failed with exit 1 (`You've hit your weekly limit · resets Dec 18, 2pm (UTC)`). Per D-108, A338 stopped cleanly and filed a blocked result (`A338-1.json`). Neither `experiments/preregistration/candidate_test.json`, `experiments/candidate_test.py`, nor row `MV-42` pins Claude or Fable: the frozen rule requires only a fresh "strong-model session" per candidate (and a separate fresh strong-model session for sameness).
- **Ruling (delegated D-031, applying D-108):** While `[supervisor] runner = "agy"` and `strong_model = "gemini-4-neon-high"` stand in `.agent/config.toml` under D-108, strong-model sessions required by frozen experiment rows (MV-42's `revise` and `same` sessions, and later `marks crosswalk` if needed) run on `agy --model gemini-4-neon-high --disable-slash-commands --input-format stream-json --output-format stream-json` (without `-p`, which `stream-json` rejects, and without `--dangerously-skip-permissions`) in an isolated empty directory `<iso>` created **outside** `/work/embed-write` and all worktrees (e.g., `/tmp/mv42-iso-<id>`, preventing upward `AGENTS.md`/`.agents/` discovery), with two verified input modes because `agy` truncates single user messages above ~190 KB:
  1. **Briefs `<= 100,000` bytes** (`revise-mark-2.txt`, all `same-*.txt`, and any `crosswalk` brief): delivered byte-for-byte via stdin as `{"event":"user","message":{"content": <brief_utf8>}}` with `--settings '{"permissions":{"allow":[],"deny":["*"]}}'` (all tools hard-denied; zero tool steps verified in the NDJSON stream).
  2. **Briefs `> 100,000` bytes** (the 8 role revision briefs, 209,228–294,591 bytes): the brief is split verbatim on line boundaries into ordered parts `part-01.txt .. part-KK.txt` inside `<iso>` (each strictly `<= 35,000` bytes and `<= 400` lines, well below `read_file`'s 46,080-byte / 800-line cap, with the concatenation's sha256 verified equal to the brief's sha256). `agy` runs with `--settings` setting `allow` exclusively to `["read_file(<iso>/part-01.txt)", ..., "read_file(<iso>/part-KK.txt)"]` and explicitly denying `command(*)`, `write_file(*)`, `edit_file(*)`, `search_web(*)`, `invoke_subagent(*)`, `read_file(/work/**)`, `read_file(/home/**)`, `read_file(/tmp/a338/**)`, `list_dir(*)`, `grep_search(*)`, `find_by_name(*)`, `read_url_content(*)`, `mcp(*)`, `schedule(*)`, `manage_task(*)`, and `send_message(*)`. The minimal wrapper prompt names only the part paths in order and instructs the model to read every part verbatim and output only the exact reply the brief asks for (no task or category hints). Verified by persisted probes: negative probe `/tmp/a338/logs/d109-negprobe.jsonl` (`e942bb6c`, `read_file(/work/embed-write/AGENTS.md)` hard-denied with `denied_actions`); positive probe `/tmp/a338/logs/d109-mode2-probe.jsonl` (`e3fb4e40`, 278,625 bytes across 9 parts, 9 full reads with zero partial reads or truncation, exact middle token and final instruction recovered).
- **Mandatory mechanical verification & audit trail per session (discard session without writing any reply if any assertion fails):**
  - Each session runs in its own isolated directory `<iso>` outside the repo/worktrees with a distinct `conversation_id`; every sameness session is a fresh session distinct from the reviser's.
  - Assert on the NDJSON stream and `~/.gemini/antigravity-cli/brain/<conversation_id>/.system_generated/logs/transcript.jsonl`: `result.status == "SUCCESS"`, non-empty `result.response`, `denied_actions` empty, and either zero tool steps (mode 1) or only `read_file` calls whose `Path` has no `..` or symlink and resolves canonically (`os.path.realpath`) to one of `<iso>/part-01.txt .. part-KK.txt`, with every part appearing in `transcript.jsonl` as a complete read (`Showing lines 1-<M> of <M>`, zero `Partial read` and zero byte-limit truncation).
  - Keep each session's exact command, Mode 2 wrapper prompt text (where used), `conversation_id`, `model` (`gemini-4-neon-high`), brief sha256, and reply sha256; write replies directly from `result.response` without printing or opening any brief or reply text (strict blindness preserved).
  - Unreadable replies follow the frozen module rules strictly: for `revise` and `same`, one further fresh session writes `reply-2.txt` (unreadable twice or unchanged stays *failed on kappa*); for `marks crosswalk`, in-place mend in the same session per `experiments/candidate_test.py`.
- **Record disclosure:** `docs/discovery/candidate-test-r313.md` states that MV-42's revision and sameness sessions ran on `gemini-4-neon-high` under D-108/D-109 while Claude was at its weekly limit.
- **Unchanged:** MV-42's freeze (`experiments/preregistration/candidate_test.json`), `experiments/candidate_test.py`, all bars, readings, caps, blindness rules, D-019, D-023, D-034, D-094, D-108.
- **Overturn:** the operator or the loop manager (D-031).

## D-110 — Autonomous backlog and GPU queue proceed without waiting on MV-33 or MV-43 (2026-12-15, operator ruling via loop-manager; recorded by planner in supervised round 49, part 288)

- **Context:** The operator cannot prioritize MV-33's marks right now and expects the large project backlog to proceed autonomously with the `gq` GPU queue actively stocked (D-102), regardless of MV-33 or MV-43.
- **Ruling:**
  1. **MV-33 and MV-43 are non-blocking:** do not let the loop or the RTX 3090s idle waiting on MV-33 marks or MV-43 edits. Keep MV-33 live on the review server (`embed-write`, port 8742) and MV-43 held offline until MV-33 marks arrive.
  2. **Stock `c0` and `c2` immediately with autonomous analysis/GPU work that does not depend on MV-33:** e.g., provisional-scheme rehearsal runs of MV-57 / MV-58 / MV-59 on disjoint non-MV-33 sections (clearly labelled LLM-built / provisional, never conflated with MV-44's final operator-edited scheme), further disjoint MV-40 / MV-56 codebook-stability runs, and G-03 / G-04 / G-05 / structure / placement / support / embedding experiments from `docs/todo-01-experiments.md`, `docs/todo-04-analysis.md`, and `docs/todo-09-corpus.md`.
  3. **Advance autonomous Track E backlog alongside active analysis lanes (D-050):** progress engineering rows across `todo-02`, `todo-04`, `todo-05`, `todo-06`, `todo-07`, and `todo-08`, keeping all gated capabilities behind their flags (invariant I6, `AGENTS.md`).
- **How it is applied (part 288):**
  - **MV-60 (`R313/A346`):** multi-head encoder live-inference bundle, `score` + gated `analysis.signals` adapter, and real `ModernBERT-base` multi-head (`K=1` vs `K=3`, long multi-chunk sections) benchmarks on RTX 3090 (`gpu.3090:6GB`) and RTX A2000 (`gpu.a2000:6GB`).
  - **MV-61 (`R313/A347`, step 1 freeze -> step 2 local `c0` run):** provisional-scheme closed-labelling rehearsal through MV-57 (`experiments/closed_labelling.py`) on ~1,500 disjoint unread discovery sentences (excluding all MV-33, MV-40, MV-42, MV-43, MV-51, MV-56, and prompt-example sections) using MV-42's audited 5 passing roles + 4 passing marks and two independent local `c0` readers (`c0.qwen3.8-27b-hq` and `c0.gemma-26b`, 0.00 USD cloud spend), feeding MV-62 (provisional multi-head MV-58 training on `3090` + G-04/G-05 rehearsals).
  - **Track E (`R313/A348`):** `LY-07` (`analysis/visibility.py`) and `LY-01` (`analysis/fast_path.py`) fast-path orchestrator wiring `LayerReconciler`, `SlowPath.forget`, `TriageSession`, and `signal_gates` (strictly behind I6 flags).
- **Changed:** supersedes the implicit hold where MV-44/MV-46 waiting on MV-33/MV-43 left the 3090s idle; relaxes D-107's restriction as needed to allow provisional-scheme rehearsals and autonomous G-03/G-04/G-05/structure/placement/support/embedding GPU runs.
- **Unchanged:** D-019, D-023, D-034 (review-gated freezes before runs), D-050 (analysis lanes always active alongside Track E), D-069, D-079, D-080, D-089, D-094 (DeepSeek spend cap), D-100, D-102, D-108, I6 (gated capabilities stay behind flags until their gate reads `passed`), and MV-33/MV-43 privacy/non-overlap rules.
- **Overturn:** the operator.

## D-111 — Parallel multi-lane rounds and a static development log on reviewserver (`--kind log`) (2026-12-15, operator ruling via loop-manager, companion to D-110; recorded by planner in supervised round 49, part 288)

- **Ruling:**
  1. **Parallelism:** keep sufficient parallel increments moving forward in each round (2–4 independent, non-conflicting lanes across Track R GPU/analysis on `c0`/`c2` and Track E engineering worktrees) instead of single-lane serial rounds, while keeping `gq` stocked (D-102) and lane scopes isolated.
  2. **Development log on reviewserver (`--kind log`):** build and maintain a static development log (e.g., `/work/reviewserver/bin/review link embed-write-log <dir> --kind log` built from `/work/reviewserver/templates/report/`, matching `/work/particlesimulation/review`) that records significant results, audited readings, gate/milestone updates, and notable changes as rounds land. Pass `--kind` when publishing new pages and mark finished review demos with `review done NAME` (reviewserver commit `63a699f`).
  3. **Strict privacy rule:** the development log never includes private corpus text, expert annotations, document IDs/titles, or edit logs — only public summaries, aggregate figures with basis, and round/PR references.
- **How it is applied (part 288):**
  - Four parallel non-conflicting lanes dispatched together (`R313/A346` MV-60 multi-head serve + 3090/A2000 bench, `R313/A347` MV-61 step 1 provisional-scheme MV-57 freeze for `c0`, `R313/A348` Track E `LY-07`/`LY-01` behind I6 flags, and `R313/A349` `LP-18` static development log builder & initial `embed-write-log` publication).
- **Unchanged:** D-019, D-023, D-034, D-050, D-069, D-079, D-080, D-089, D-094, D-102, D-108, D-110, I6, and private-data gitignore/publication boundaries.
- **Overturn:** the operator.

## D-112 — Expand both sentence-level roles and marks, and diagnose/strengthen LLM labelling prompts and definitions before re-testing (2026-12-15, operator ruling & addendum via loop-manager; recorded by planner in supervised round 49, part 288)

- **Context:** MV-42 (PR #1416, audited) passed only 5 roles (leaving `43.5 %`–`56.1 %` of sentences in `outside`) and 4 marks (`hedged`, `cites a source`, `quantified`, `evaluative`; dropping `boosted` and 9 of 14 candidate roles).
- **Ruling (operator, original + addendum):**
  1. **Insufficient coverage for a genuinely helpful writing tool:** neither 4 passing marks nor 5 passing roles leaving ~50 % of sentences uncovered is sufficient. We need larger coverage and more working role categories as well as more practical writer-facing marks (e.g., revising/retesting `boosted` and adding high-value corpus-grounded Stage 1 marks such as epistemic/argumentative, comparative, scope/limitation, causal, signposting, or grounds-related marks).
  2. **Root-cause suspicion:** the operator specifically suspects the LLM-based labelling has not been sufficient in **prompt design and category definitions** for the task.
  3. **Required Track R work on `c0`/`c2` (strictly disjoint from MV-33, logging results to `embed-write-log` under D-111):**
     - **(a) Diagnose failure modes** of the 9 dropped roles, dropped `boosted` mark, and the `43.5 %`–`56.1 %` uncovered `outside` sentences (confusion pairs, ambiguous/overlapping definitions, missing role categories, prompt formatting/boundary failures);
     - **(b) Materially strengthen** the labelling prompts, operational definitions, contrastive boundary rules, and worked examples for **both roles and marks**, then re-test inter-reader agreement and coverage on `c0`/`c2` under the frozen reliability protocol (D-034, D-023).
- **How it is applied (reconciled alongside D-110/D-111):**
  - Drafted **MV-63** (`docs/todo-09-corpus.md`): Step 1 (diagnostic analysis of MV-42's dropped roles/mark and `outside` sentences on stored MV-42 outputs + strengthened expanded role/mark prompt & definition design, zero MV-33 docs); Step 2 (review-gated frozen reliability & coverage re-test on `c0`/`c2` local models over strictly disjoint non-MV-33 sections, logged to `embed-write-log`).
  - Running lane `R313/A347` (`MV-61` step 1) continues cleanly as an infrastructure/pipeline rehearsal of MV-57 on `c0` (never conflated with MV-44 or D-112's expanded scheme); MV-63 starts immediately in the next round as top Track R priority.
- **Unchanged:** D-019, D-023, D-034, D-050, D-069, D-079, D-080, D-089, D-094, D-100, D-102, D-108, D-110, D-111, I6, and strict MV-33 non-overlap/privacy rules.
- **Overturn:** the operator.

## D-113 — TL;DR academic style, singular synthetic examples, and Appendix provenance for `embed-write-log` (2026-12-15, operator ruling via loop-manager, refining D-111 / LP-18; recorded by planner in supervised round 89)

- **Context:** The operator reviewed the live `embed-write-log` page (`PR #1480`) and found it too diary-like and cluttered with round-by-round prose, SHA hashes, lease IDs, and test-count strings.
- **Ruling:** Refactor `LP-18` (`scripts/build_dev_log.py` / `embed-write-log`) so the development log is much more **TL;DR**, focused on progress and overviews of results, singular concrete examples, and a clear academic style:
  1. **Concise TL;DR progress & results overview first:** lead with clear academic prose and compact summary tables showing trajectory across iterations and what works vs. what is challenging.
  2. **Singular concrete illustrative examples (strictly synthetic/invented — zero private corpus text):** show roles, marks, and system outputs cleanly using invented examples.
  3. **Clean main body:** remove verbose round-by-round diaries, SHA hashes, lease IDs, and test-count clutter from the main body; tuck any audit/provenance detail into compact collapsible footnotes or an Appendix (`<details>`).
- **Unchanged:** D-111 strict privacy rules (zero private corpus text, expert annotations, doc IDs/titles, or edit logs), `/work/reviewserver/templates/report/` verbatim assets, and `--kind log` publication.
- **Overturn:** the operator.
- **Addendum (2026-12-15, operator ruling via loop-manager; recorded by planner in supervised round 94):** The operator reviewed `embed-write-log` (`PR #1483`) and ruled it is still much too bloated. Refactor `LP-18` (`scripts/build_dev_log.py` / `embed-write-log`) to satisfy four strict rules:
  1. **Hard length cut:** reduce `embed-write-log` to **≤ 20 % of its PR #1483 length** (an 80 % cut; PR #1483 baseline `62,029` B HTML / `6,409` rendered words → target **≤ 12,400 B / ≤ 1,280 rendered words** total, ruthless academic TL;DR: 1–2 sentences + compact numbers per section, zero filler/repetition; drop massive multi-table Appendix dumps).
  2. **NO CI / PR / commit vanity metrics in the main page:** drop PR counts/numbers, commit counts, test-suite totals, SHA hashes, and lease IDs from the main view.
  3. **Add 2 simple, clear, non-extensive inline SVG progress plots** (light/dark-safe, academic figure style, using CSS vars / `currentColor`):
     - **(a) North Star metric:** small-model held-out role & mark κ + sentence coverage % vs. the LLM teacher ceiling across iterations toward Stage 1;
     - **(b) Backlog burndown:** total backlog items, remaining open items, and items added vs. burned down over time (from `docs/todo.md` history, with clean snapshot fallback when `.git` is absent).
  4. **Keep singular synthetic examples crisp:** 1 line each, zero private corpus text.

## D-114 — Controlled local-3090 test of the atomic-category hypothesis against MV-67 v3, with strong-model design authorization (2026-12-15, operator ruling + refinement + correction + model authorization via loop-manager; recorded by planner in supervised round 89)

- **Hypothesis (operator):** Compound `X_or_Y` labels (where two distinct concepts are jammed into one label, e.g., `define_or_classify` or `propose_or_recommend`) and vague/directionless labels (e.g., `boosted`, which does not state which direction) blur boundaries and hurt precision. Single, clear, unambiguous, distinctive atomic categories — even with more total categories — are hypothesized to perform better.
- **Ruling (incorporating refinement & correction):** Freeze a controlled local-3090 experiment (**MV-71**) proving or disproving this assumption against **MV-67 v3** (`14` disjoint non-MV-33 docs / `1,212` sentences, `$0.00` cloud spend):
  1. **Semantic evaluation of every `_or_` label (no mechanical splitting):** evaluate every `_or_` role and mark in MV-67 v3 strictly on its own semantics:
     - **Split** whenever the two halves are distinct concepts into separate unambiguous atomic labels — explicitly including `define_or_classify` -> `define` + `classify` AND `propose_or_recommend` -> `propose` (putting forward a hypothesis/design/idea) + `recommend` (advising a concrete action/choice).
     - **Replace with one single clearer descriptive label** ONLY when the two halves are truly synonyms for one single concept.
     - **Make vague/directionless marks explicit and distinctive** (e.g., `boosted`).
  2. **Controlled dual-3090 measurement (`c0` + `c2`):** run both local RTX 3090 readers (`c0.qwen3.8-27b-hq` and `c2.gemma-26b`, matching MV-67's readers and `$0.00` cloud spend) and measure **atomic kappa**, **coverage** (`outside` rate), AND **rolled-up parent kappa** (deterministic many-to-one mapping back to MV-67 v3 parents) vs. MV-67 v3 (plus small-encoder learnability if promising).
  3. **Reporting:** report the clear verdict with singular synthetic examples on `embed-write-log` in D-113 style.
- **Model authorization (operator, 2026-12-15):** For keystone planning/design challenges that directly affect the value of the final solution — specifically designing the clean atomic roles & marks taxonomy for D-114 in **MV-71 Step 1** — the loop is explicitly authorized to consult a stronger model (`gemini-4-carbon-high` or `gemini-4-hydrogen-high` via `agy --model`). Routine rounds, reviews, and standard lanes remain on the default model.
- **Unchanged:** D-019, D-023, D-034 (review-gated freeze before any model requests), D-050, D-069, D-089, D-094, D-102, D-108, D-110, D-111, D-112, D-113, I6, and strict MV-33 non-overlap/privacy rules.
- **Overturn:** the operator.

## D-115 — Strategic round 167: pivot D-112 critical path from raw scaling to operational `G-04` 10-head visibility/triage (`MV-90`), `G-05` false-flag operating points (`MV-91`), and `G-03` late-chunking/whitening/OOF-embedding benchmarks (`MV-92`) (2026-12-16, planner, strategic round on the strong model, D-014, supervised round 167; delegated, D-031)

- **Compared (`docs/architecture.md` & `docs/decisions.md` vs. observed `main` `378b5a9`):**
  - **Gates & Phasing:** Phase 0 remains open; **`0 / 12` gates read `passed`** (`experiments/results/G-01.md` is the sole gate file on `main`, two epistemic detectors each reading "provisional detector", LLM-built, zero expert judgment; `G-02` paused behind moves/structure/placement per D-039, PR #922 parked; `G-03`, `G-04`, `G-05` have no gate result files).
  - **Done vs. Seen:** `docs/todo.md` tracks `174 / 462` done (all Track E modules across `todo-02`..`todo-08` remain behind I6 flags with `analysis.signal_gates = 0` violations, synthetic-tested only; nightly CI green `49817840345` on `6edfdc3`; DeepSeek spend `1.54 / 20.00 USD`, cap `18.00 USD`).
  - **Track R D-112 breakthrough on `main` (`$0.00` USD local RTX 3090s, LLM-built, zero human judgment):** `MV-84` (`5×` `ModernBERT-large`, `6,037` zero-overlap sents / `24` docs, `PR #1549`) passed D-023 audit as **`scales_beyond_3x`** (`shared__role = 0.7257 [0.6890, 0.7517]`, `7/7` passing marks `0.7647..0.9328` all CI-cleared, `boosted = 0.4589`, `0` stalls/`15` fits, bit-exact fold-0 serve parity at `~119 ms/section` on RTX 3090); `MV-88` (`5×` `ModernBERT-base`) is queued on both 3090s (`A470`); `MV-89` (`PR #1550`, audited) showed `3×` `MV-76` `max_prob` flags disagreements (`error_auroc = 0.7769` CV / `0.7762` ext), OOF temperature scaling cuts `ECE` `0.0651 -> 0.0170` / `0.0552 -> 0.0301`, and OOF `g04_10pct_policy` accepts `60.33%` externally at `9.98%` err (`κ = 0.8511`); the `G-05` precursor triangle (`MV-83`, `MV-85`, `MV-86`, `MV-87`, all audited on `3×`) showed bigrams are stickiness-only, **BGE-M3 topic beats moves on placement by `+0.135..+0.205` with moves redundant**, and size-bias-free `move_cooc` lifts missing-move `presence_macro_auc` by `+0.1025` over length and `+0.0828` over topic externally.
  - **Blocked / Owed (D-110 non-blocking):** `MV-33` blind marks, `MV-43` scheme edits, `CE-04` `[H]`, `D-086` concurrence. Zero human judgment exists on D-112 v3, blocking formal closure of `MV-44`, `MV-46`, and gate verdicts.
  - **Corpus-pool finding (probed before planning):** after `MV-78`, the remaining eligible non-MV-33 discovery pool holds `6,681` sentences across **only `4` documents** (`[3469, 2407, 602, 203]`, `0` fold-2 docs), so labelling another raw discovery batch from those 4 documents would yield poor document-cluster diversity compared with evaluating `G-03`/`G-04`/`G-05` across all `24` discovery documents.
- **Priority check & re-ranking (D-009, D-011, D-039, D-102, D-110, D-111, D-112):**
  - D-110/D-112 Track R remains top priority for earliest autonomous feedback, **re-ranked** from raw encoder scaling and pairwise AUCs to **operational gate-bar verification on `5×` `MV-84` plus `G-03` offline embedding benchmarking** (`docs/todo.md` Critical path updated):
    1. Carry `A474` (`LP-18` dev-log refresh) and `A470` (`MV-88` `5×` `ModernBERT-base` dual-3090 fits).
    2. **`MV-90` (pure CPU, `$0.00` USD):** `5×` `MV-84` Full 10-Head `G-04.2` / `G-04.4` / `LY-03` / `LY-07` Operational Disagreement, Per-Role/Per-Mark Visibility Bands (`<= 10%` / `10–30%` / `> 30%`), OOF Temperature Calibration, Selective Triage (`MV-84` vs `MV-76` paired on `3×`), and Single-Seed (`K=1`, `~40 ms/section`) vs 3-Seed (`K=3`, `~119 ms/section`) `LY-01` Live-Latency Trade-Off.
    3. **`MV-91` (pure CPU, `$0.00` USD):** `5×` `MV-84` & BGE-M3 `G-05` Operational Flagging Discovery directly measuring `architecture.md` §6's actual gate bars (**`Precision >= 0.70 @ Recall >= 0.50`** and **`<= 1.0` false flag per unperturbed document**) on cross-paragraph placement (`bge_centred_loo` vs `mv84_role_loo` vs `hybrid_oof`), section missing-move deletion (`move_cooc` / `move_plus_marks` vs `length_base_rate` vs `bge_topic` vs `hybrid_oof`), plus D-091 derived writer-signal base rates (`unsupported` & `overreach`) on unperturbed `5×` `MV-84` outputs.
    4. **`MV-92` (offline RTX 3090s `c0`/`c2`, `$0.00` USD — frozen ahead per D-102 so `c0`/`c2` stay stocked right behind `A470` `MV-88`):** `G-03` (`G-03.2`–`G-03.5`) Late-Chunking, Per-Level Whitening & `MV-84` OOF Representation Embedding Benchmark across all `24` discovery docs (`6,037` sents, `5` verbatim folds) using 100% locally cached models (`BAAI/bge-m3` independent vs late-chunked, `paraphrase-multilingual-MiniLM-L12-v2`, frozen `ModernBERT-large` late-chunked, and strictly OOF `MV-84` hidden states; raw, doc-centred, and OOF ZCA-whitened) on Task 1 move classification (`G-03.3`), Task 2 cross-document exemplar retrieval (`G-03.4`/`EX-02`), Task 3 cross-paragraph placement (`MV-86`/`G-05`), and Task 4 cold/warm latency per 1,000 words + truncated dimensions (`G-03.5`).
- **Single biggest risk the loop can reduce now:** that Stage 1's strong `5×` agreement (`MV-84`) and pairwise AUCs (`MV-86`/`MV-87`) mask operational gate failures — either individual roles/marks exceeding `G-04`'s `30%` hide threshold, `G-05` placement/missing-move detectors blowing past `<= 1` false flag per unperturbed document at `P >= 0.70 @ R >= 0.50` (requiring the slow-layer fallback of `architecture.md` §6), or `G-03` leaving exemplar retrieval (`EX-02`) and placement on a suboptimal embedding/chunking arm while `c0`/`c2` run dry after `MV-88`.
- **Operator-only decisions:** No new `open` note raised prematurely in Round 167; once `MV-90` and `MV-91` are D-023-audited, the loop will hold complete operational `G-04` and `G-05` evidence to present one bounded Stage-1 architecture & D-100 touchpoint brief if needed. Existing non-blocking owed items (`MV-33`, `MV-43`, `CE-04` `[H]`, `D-086`) stay unchanged.
- **Unchanged:** I1–I9, D-019, D-023, D-034, D-039, D-050, D-069, D-079, D-080, D-089, D-094, D-100, D-102, D-108, D-110, D-111, D-112, D-113, D-114.
- **Overturn:** the operator any item; the loop manager any planner choice (D-031).

## D-116 — Cross-domain public OOD evaluation pool (arXiv CC-BY + Project Gutenberg public-domain prose) for zero-shot `MV-84` evaluation (2026-12-16, operator ruling + addendum via loop-manager; recorded by planner in supervised round 169)

- **Context:** All D-112 multi-head encoder evaluations to date (`MV-68`–`MV-84`, `MV-88`–`MV-92`) have measured in-domain held-out documents from the private discovery split while keeping the locked private `test_half` untouched. To measure genuine cross-domain generalization of our distilled `5×` `ModernBERT-large` model (`MV-84`) across unseen domains, prose styles, and rare marks without burning private `test_half`, the operator authorized a larger open-license/public-domain OOD evaluation pool.
- **Ruling (15:31Z) + Addendum (15:32Z):**
  1. **Cross-domain public OOD pool (~30–50 documents):** Authorized to fetch open-license (`CC-BY` / permissive) arXiv papers spanning diverse domains (e.g., CS, physics, engineering/`eess`, quantitative biology, statistics, economics/social sciences) **plus** public-domain documents from Project Gutenberg (specifically non-fiction / essays / treatises / humanities & social-science prose) so the OOD pool covers non-STEM essay/prose styles as well as STEM/econ/social-science papers.
  2. **Private locked `test_half` untouched:** Keep the private corpus locked `test_half` completely untouched (zero overlap, do not burn `test_half` yet).
  3. **Strict separation & provenance manifest (respecting I9):** Store the public OOD pool strictly separate from the private corpus under gitignored `output/public-ood-eval/` with an explicit license / public-domain provenance / source URL / SHA-256 manifest. No private corpus text may mix with it; network access is restricted to an explicit opt-in offline-dataset-prep CLI `fetch` step (never in product code, unit tests, or offline scoring/evaluation).
  4. **Same dual-teacher closed-labelling & zero-shot `MV-84` evaluation under `gq` leases:** Run the same D-112 v3 dual-teacher local closed-labelling pipeline (`c0.gemma-26b` + `c2.qwen3.8-27b-hq`, `$0.00` USD cloud spend, under `gq` leases and D-089 unload rules; operator also confirmed the Gemma notice may be included if publishing a distilled checkpoint on Hugging Face later) to evaluate `MV-84` zero-shot OOD across all domains and rare marks, reporting per-domain breakdowns and whole-document cluster bootstrap 95% CIs under D-034 Step 1 freeze -> Step 2 run -> D-023 clean-room audit.
  5. **Scheduling:** Record in `docs/decisions.md` and `docs/todo-01-experiments.md` (`OOD-01`) and schedule alongside ongoing D-115 work (`MV-88`, `MV-90`, `MV-91`, `MV-92`) without interrupting active lanes.
- **Unchanged:** I1–I9, D-019, D-023, D-034, D-039, D-050, D-069, D-081, D-089, D-094, D-102, D-108, D-110, D-111, D-112, D-113, D-115, and strict private-corpus / `test_half` isolation.
- **Overturn:** the operator.

## D-117 — Cloud DeepSeek API 3rd-judge tie-breaker & public ambiguous/rare-term training dataset on open-license documents, gated on one advisory `gemini-4-carbon-high` surgical rubric pass, with cloud budget cap raised to $50 USD (2026-12-17, operator ruling + addenda via loop-manager; recorded by planner in supervised round 215)

- **Context:** Across D-112 v3 (`MV-67`, `MV-71`, `MV-84`, `OOD-01`) local dual-teacher labelling (`qwen3.8-27b-hq` vs `gemma-26b`), `7/7` passing marks and the `8` substantive roles generalize well, whereas `scope_or_limitation` (where Gemma fires 2–3.5× more often than Qwen), `boosted` (rare), and ambiguous role boundary cases show substantial local-teacher disagreement. Under Invariant I9, private corpus text must remain strictly local, while public open-license documents (`arXiv CC-BY` + `Project Gutenberg`, D-116) can be judged via cloud APIs with zero private-data exposure.
- **Ruling (04:50Z) + Addendum 1 (04:50Z) + Addendum 2 (04:55Z):**
  1. **Mandatory pre-spend gate — ONE advisory-only `gemini-4-carbon-high` surgical rubric pass (04:55Z addendum):** Before spending **any** cloud DeepSeek API budget under this ruling, run **one** advisory-only `gemini-4-carbon-high` consultation pass (keystone justification per global rule: taxonomy & prompt-definition bottleneck before spending cloud API budget and GPU training) to sharpen **only** the ambiguous categories:
     - Keep the `7` passing marks (`0.76–0.93` CV / `0.78–0.90` OOD) and strong core roles completely intact — do not destabilize what already works.
     - Focus surgically on: **(a) `scope_or_limitation`** (using `MV-67`/`MV-71`/`MV-84`/`OOD-01` disagreement data: decide drop vs atomic `flags_limitation` vs crisp boundary), **(b) `boosted`** (lock the sharper `epistemic_certainty` framing that lifted teacher κ `0.58 -> 0.69`), and **(c) the top 2–3 role confusion pairs** driving Qwen-vs-Gemma disagreements.
     - **Advisory only:** `gemini-4-carbon-high` produces the diagnosis, sharpened boundary definitions, negative tests, and DeepSeek adjudication prompt; default-model lanes implement, D-034 freeze, and then execute the budgeted DeepSeek tie-breaker & public (`arXiv CC-BY` + `Gutenberg` only, zero private text per I9) training top-up within the `$50` USD cap.
  2. **Cloud DeepSeek API authorized on public open-license text ONLY (after step 1):** Authorizes using the cloud DeepSeek API (`DEEPSEEK_API_KEY` in `.env`) **strictly on PUBLIC open-license documents** (`arXiv CC-BY` + `Project Gutenberg` — **NEVER** private corpus text, strictly preserving Invariant I9 and keeping the locked private `test_half` completely untouched) for two goals:
     - **(a) 3rd-judge tie-breaker:** Adjudicate `qwen3.8-27b-hq` vs `gemma-26b` disagreements on public `OOD-01` sentences (especially `scope_or_limitation`, `boosted`, and ambiguous roles) to diagnose which local teacher is right and settle how to handle `scope_or_limitation` (e.g., drop vs atomic `flags_limitation` vs adjudicated label).
     - **(b) Cleaner public training / top-up dataset:** Construct a higher-signal public training / top-up dataset for the ambiguous and rare categories (`boosted`, `scope_or_limitation`, ambiguous roles) using DeepSeek adjudication on public open-license text, so the distilled `ModernBERT-large` encoder improves on weak/rare heads without touching locked private `test_half` (and remains cleanly reusable for a future public Hugging Face release).
  3. **Cloud API budget cap raised to `$50` USD (amending D-094's `$20` USD cap):** Raises the cumulative cloud DeepSeek API budget cap from `$20.00` USD to **`$50.00` USD** (currently `~$1.54` USD spent across `MV-40`, `MV-56`, and `MV-42`; keeping D-094's `$2.00` safety buffer so no run starts whose spending cap would bring the cumulative total above **`$48.00` USD**, and work stops before `$50.00` USD).
  4. **D-034 freeze, budget caps & privacy guards:** Every cloud DeepSeek run must be preregistered and frozen under D-034 with explicit expected token counts, provider price, a hard per-run USD spending cap (`1.5×` estimate, enforced before every request), strict code-enforced provenance checks refusing any non-public / private-corpus path (Invariant I9), and actual USD spend logged in its result and in `docs/todo.md` (and reflected in the next `LP-18` dev-log refresh).
  5. **Scheduling:** Schedule alongside active local-GPU lanes without interrupting running jobs.
- **Unchanged:** I1–I9 (zero private corpus text ever sent to cloud APIs), D-019, D-023, D-034, D-039, D-050, D-069, D-081, D-089, D-094 (token/cap accounting rules kept; total cap raised `$20 -> $50` USD), D-102, D-108, D-110, D-111, D-112, D-113, D-115, D-116, and strict private-corpus / `test_half` isolation.
- **Overturn:** the operator.

## D-118 — Strategic round 250: close the active 4-lane rescue wave (`MV-118`–`MV-121`), then pivot from 24-doc discovery micro-tweaks to cross-domain public-OOD signal generalization (`OOD-04`) and parallel Track E fast-layer product wiring behind I6 flags (2026-12-17, planner, strategic round on the strong model `gemini-4-neon-high`, D-014, supervised round 250; delegated, D-031)

- **Compared (`docs/architecture.md` & `docs/decisions.md` vs. observed `main` `19bf6aa0`):**
  - **Gates & Phasing:** Phase 0 remains open; **`0 / 12` gates read `passed`** (`experiments/results/G-01.md` is the sole gate file on `main`, two epistemic detectors each reading "provisional detector", LLM-built, zero expert judgment; `G-02` paused behind moves/structure/placement per D-039, PR #922 parked; `G-03`–`G-12` have no gate result files).
  - **Done vs. Seen & Track E Drift:** `docs/todo.md` tracks `205 / 496` done (`41.3%`; subsystem checkboxes hold `343` `[x]`, `42` `[~]` partial, `191` `[ ]` open — summary-table bookkeeping lag across older ticked rows, noted honestly). Nightly CI is green (`50044004119` `success`); cumulative DeepSeek cloud spend is `$3.41 / $50.00 USD` (`$48.00` ceiling, D-117). Every Track E capability in `todo-02`–`todo-07` was implemented through `PR #1509` (2026-12-15) and sits `partial` behind I6 flags (`analysis.signal_gates = 0` violations, synthetic-tested only), with **zero Track E commits across the last 121 PRs (`PR #1510`–`#1630`)**.
  - **All 8 Stage-1 Signals (`architecture.md` §5.6) Measured (strictly LLM-built/provisional, `$0.00` local 3090s except `$3.41` DeepSeek, zero human judgment on D-112 v3, locked private `test_half` untouched):**
    1. **Moves & 7 Marks (`MV-84`/`MV-90`/`OOD-01`, `G-04`):** `ModernBERT-large` `κ = 0.7257` CV / `0.7337` OOD (`0.7517` STEM, `0.6509` prose), `7/7` passing marks `0.76–0.93`, calibrated OOF triage (`<= 10%` error accept band), `~40 ms/section` (`K=1`). Weak heads: `boosted` (`0.4589`) & `scope_or_limitation` (`OOD-02` DeepSeek tie-breaker read `invalid_run` on role self-relabel `0.8067 < 0.88`; `OOD-03` deferred).
    2. **Redundancy (`MV-117`, `RD-01`/`RD-02`, `PR #1630`):** clears provisional bar (`two_layer = 0.9924`, `fast_rd_oof = 0.9856`, standalone `DeBERTa-NLI = 0.9812 @ 36.5 ms/pair`, `1.67` actionable non-recap pairs/doc).
    3. **Meaning Preservation (`MV-107`, `G-08`):** `0.9746` ROC-AUC / `0.8927` precision (`FactCG` + `DeBERTa-NLI` fast).
    4. **Register Fit (`MV-109`, `G-06`):** clears provisional bar on Qwen cross-gen (`0.8049 @ 27.5 ms/sent`); **`MV-120` (`A557`)** freezing true cross-family (`gemma-26b` + `granite-4.1-30b`) + full-corpus unperturbed `FF/doc`.
    5. **Placement (`MV-102`/`MV-108`/`MV-111` A1, `G-05`):** `P@R50 = 0.8200`, `1.125 FF/doc` (`+3` FF above `<= 1.0`); **`MV-121` (`A558`)** freezing cross-paragraph `DeBERTa-NLI` + `FactCG` relocation rescue.
    6. **Unsupported Claims (`MV-103`/`MV-114`/`MV-116`, `G-07.3`):** **`MV-118` (`A555`)** Step 2 finishing now (section-context + length-debiased fast rescue; unaudited until PR & D-023 audit).
    7. **Support Retrieval (`MV-104`/`MV-110`/`MV-112`/`MV-115`, `G-07.2`):** **`MV-119` (`A556`)** running `rerank qwen38_27b` on RTX 3090 `c0` (`c870811c5a`, Option A symmetric top-40 listwise rescue).
    8. **Missing Moves (`MV-101`/`MV-105`/`MV-113`, `G-05`):** `PR-AUC = 0.8187` / `0.8472` (`len_gated_ge8`), still `2.375–3.792 FF/doc@R50` vs `<= 1.0 FF/doc` bar (multi-seed and slow verifier gave `no_gain_over_mv101_hybrid`).
  - **Blocked / Owed (non-blocking per D-110):** `MV-33` blind marks, `MV-43` scheme edits, `CE-04` `[H]`, `D-086` concurrence; open non-round PRs `#1220` (draft), `#922` (parked).
- **Priority check & re-ranking (D-009, D-011, D-039, D-050, D-102, D-110, D-111, D-115, D-116):**
  - Continuing to spin out `MV-122+` micro-tweaks on the same `24` private discovery documents no longer gives the earliest real feedback — it risks **24-doc discovery-split overfitting** while leaving our audited fast-layer breakthroughs unwired from `analysis/` and `service/`. `docs/todo.md`'s critical path is therefore re-ranked:
    1. **Finish the active 4-lane rescue wave (`MV-118` `A555`, `MV-119` `A556`, `MV-120` `A557`, `MV-121` `A558`)** through D-034 / Step 2 / D-023 audit, queueing `MV-120` and `MV-121` Step 2 onto the RTX 3090s immediately upon Step-1 merge (D-102).
    2. **Pivot post-`MV-121` Track R to zero-shot out-of-domain generalization of Stage-1 signal detectors on the 40 public open-license `OOD-01` documents (`arXiv CC-BY` + `Project Gutenberg`, `$0.00` USD local RTX 3090s, private locked `test_half` completely untouched):** starting with **`OOD-04` (`R313/A559`, Step 1 blind freeze)** testing audited `MV-117` (`RD-01`/`RD-02` fast `DeBERTa-NLI` + `FactCG` + `section_rule` vs cross-model slow `qwen4-35b`/`qwen3.8-27b`) across all `8` unseen public domains (`30` STEM/econ + `10` Gutenberg non-fiction prose), keeping the 3090 queue stocked 3 runs ahead (`MV-120`, `MV-121`, `OOD-04`) per D-102.
    3. **Resume parallel Track E product-stack integration alongside Track R behind I6 flags (D-050, D-110 item 3, D-111 item 1):** starting with **`R313/A560` (`RD-02` / `LY-01` fast-first two-layer redundancy upgrade)** in `analysis/redundancy_recap.py` + `analysis/fast_path.py`, translating audited `MV-117`'s fast-first + uncertain-pair slow-LLM triage design into stdlib product code strictly behind the `G-04` `redundancy` flag (default OFF per I6).
    4. **Stage-1 Gate-Readiness Brief & `LP-18` Dev-Log Refresh (next round after `MV-118`–`MV-121` audit):** publish one concise `LP-18` update (`embed-write-log`) and evaluate whether to raise one bounded operator decision brief on formal gate runs (`G-03`–`G-08`) and locked `test_half` opening (no premature `open` note raised in Round 250 while `MV-118`–`MV-121` are actively finishing).
- **Single biggest risk the loop can reduce now:** the **Discovery-to-Product & Validation Chasm** — all Stage-1 signal discoveries (`MV-90`–`MV-118`) rest on the same `24` private discovery documents with zero cross-domain OOD signal checks and zero wiring of audited fast-layer breakthroughs into the `analysis/` product modules, risking discovery-split overfitting and silent interface drift before formal gate runs.
- **Whose this is:** the planner's (D-031). **Unchanged:** I1–I9, D-019, D-023, D-034, D-039, D-050, D-069, D-079, D-080, D-081, D-089, D-094, D-100, D-102, D-108, D-110, D-111, D-112, D-113, D-115, D-116, D-117, and strict private-corpus / `test_half` isolation.
- **Overturn:** the operator any item; the loop manager any planner choice (D-031).

## D-119 — Schedule two unscheduled gaps (`OOD-05` D-117 Track (b) self-consistency-filtered public top-up set & `MV-122`/`MV-123` final production checkpoint + one-shot `test_half` prep) as `agy --model claude-opus-5-5-medium` lanes alongside D-118 work (2026-12-17, operator ruling via loop-manager, 16:05Z & 16:06Z clarification, Round 251)

- **Decision:** Schedule two unscheduled gaps immediately alongside D-118 work without interrupting running lanes, keeping both RTX 3090s and CPU stocked (D-102):
  1. **Gap 1 — `OOD-05` (`docs/todo-01-experiments.md`, D-117 Track (b) public training/top-up set):** Because `OOD-02` Track 1 read `invalid_run` on role self-relabel (`0.8067 < 0.88`, while marks already passed `0.9574`), build a cleaner public-only (`arXiv CC-BY` + `Project Gutenberg` only, zero private text per I9) top-up set for the ambiguous/rare heads using DeepSeek adjudication, accepting only labels that pass a pre-registered DeepSeek self-consistency filter (e.g., keep role labels only where DeepSeek re-reads agree; marks already passed `0.9574`). Stay within the `$50.00` USD total cap (`$3.41` spent, `$48.00` ceiling) and budget-cap the run (D-034, D-094, D-117).
  2. **Gap 2 — `MV-122` & `MV-123` (`docs/todo-09-corpus.md`, final production checkpoint + one-shot `test_half` prep):**
     - **`MV-122`:** Freeze and train one full-data `ModernBERT-large` production checkpoint with **8 roles + 8 marks** (the `7` passing marks + `epistemic_certainty`; **`scope_or_limitation` DROPPED** per the D-117 carbon advisory Option (i)), with `MV-89` temperature scaling and calibrated thresholds baked into the serve bundle, optionally including Gap 1's (`OOD-05`) public top-up if it passes its pre-registered gate. Do **NOT** touch the locked private `test_half`.
     - **`MV-123`:** Following row preparing (but **NOT** running) the one-shot locked private `test_half` evaluation.
- **Runner & model clarification (16:06Z):** Launch the lanes for `OOD-05` and `MV-122` through the Antigravity CLI (`agy --model claude-opus-5-5-medium`, Herdr `--kind agy`), **NOT** the Claude Code CLI (`claude`) or its quota; D-108 `runner = agy` stays in force, and each lane's result records its launch command. `claude-opus-5-5-medium` is not `carbon`/`hydrogen`, so the global model escalation rule is unaffected. Rest of the loop stays unchanged (default lanes; `strong_model = gemini-4-neon-high` for diagnose/strategic rounds and high-risk reviews).
- **Whose this is:** the operator's. **Unchanged:** I1–I9, D-023, D-034, D-069, D-081, D-089, D-094, D-102, D-108, D-110, D-117, D-118, and strict locked private `test_half` isolation.

## D-120 — The supervised loop and its executor lanes return to Claude Code; D-108's `agy` period ends (2026-12-18, operator ruling via loop-manager, 21:58Z)

- **Context (observed 2026-12-18 21:55Z, by the loop-manager):** Both `agy` quotas are exhausted. The `agy` CLI logs name the resets: "Individual quota" at `2026-12-21 19:53 UTC` and "Third-party quota" (Claude models through `agy`) at `2026-12-24 15:59 UTC`. The planner got HTTP 429 on every prompt from supervised round 252 on; rounds 252–255 were recycled and the supervisor halted at `2026-12-18 05:12 UTC` ("unresolved after diagnosis: recycled"). PR #1636 (`107297b6`) makes the supervisor wait out `agy` quota notices. Claude Code works again (its weekly limit reset on `2026-12-18`); Codex was recorded as limited until `2026-12-19` and was not re-checked.
- **Ruling (operator's words):** "you are to take over the development and continue with claude code, you may use opencode/codex when seen reasonable. Handle the open agy panes accordingly, complete what should be completed, close what should be closed."
- **Changed:**
  1. D-108 is overturned by its own clause: `[supervisor] runner = "claude"` in `.agent/config.toml`, and the `strong_model` line is removed, so diagnosing and strategic rounds and high-risk reviews use `claude-fable-5-2` again (D-014). Planning, review, merge and executor lanes run on Claude Code. The planner may place lanes on Codex or OpenCode where that is reasonable; this replaces D-001's default (executor lanes on Codex, Claude only when Codex cannot run), and D-008 stands (a Codex limit is never a reason to wait). Debt: the supervisor's round prompt for the `claude` runner still carries D-001's line "Executor lanes run on Codex"; until `scripts/round_supervisor.py` is updated through a reviewed PR (high-risk path, D-014), this ruling takes precedence over that line.
  2. D-109 applied only while D-108 was active, so it lapses with it: strong-model sessions that a frozen row requires run on the Claude strong model again, unless the row's frozen record itself names another model, which stays as frozen. Runs already made under D-109 keep their record. (This follows from D-109's own condition; it is not a new ruling.)
  3. D-119's runner clause (`agy --model claude-opus-5-5-medium`, "NOT the Claude Code CLI") is replaced: the `OOD-05` (`A562`) and `MV-122` (`A563`) lanes launch on Claude Code. Their rows, scope, caps and gates are unchanged. Loop-manager's reading, not the operator's words: the operator's model choice for these two lanes (Claude Opus 5.5) stands and only the CLI changes; each lane's result still records its launch command.
- **Carried `agy` lanes (all four `agy` processes had ended on a 429; their panes were at a shell prompt):**
  - `A556` (`MV-119` S2): results are committed at `fab6a433` in its worktree and not pushed. Complete it: confirm the head-bound checks and the full gate (lease `44cfd6c158`), push, open the PR and write the result file. No rerun of finished stages.
  - `A561` (`MV-120` S2): the `gemma_26b` and `granite_30b` rewrites are on disk (`output/moves/mv120-r313/`). Resume at `embed-rewrites`, then `fit` and `evaluate`, in a Claude Code lane; do not repeat the rewrites.
  - `A562` and `A563` never started (429 at launch); launch them fresh on Claude Code from their packets.
- **Housekeeping done by the loop-manager on this ruling:** closed the `agy` loop-manager tab (its 30-minute watch got a 429 on every tick), the halted loop tab, the tabs of six cancelled lanes (`A316`, `A320`, `A385`, `A412`, `A483`, `A533`) and the two dead launch tabs of `A562`/`A563`. No worktree was removed by hand. The `A556` and `A561` tabs are kept for their scrollback until the planner has taken the lanes over.
- **Whose this is:** the operator's. **Unchanged:** I1–I9, D-002 / D-010 (merge authority and `merge_guard.py`), D-012, D-014, D-017, D-023, D-034, D-050, D-069, D-081, D-089, D-094, D-102, D-110, D-117, D-118, the rest of D-119, and strict locked private `test_half` isolation.

## D-121 — Strategic round 256: the order of D-118 stands; a person's look at the present scheme is prepared before the one-shot test is asked for (2026-12-18, planner, strategic round on the strong model `claude-fable-5-2`, D-014, supervised round 256; delegated, D-031)

- **Compared (`docs/architecture.md` and this file against `main` `9bd2cf9b`):**
  - **Gates and phases:** Phase 0 is open and 0 of 12 gates read `passed`. `experiments/results/G-01.md` is the only gate file (two detectors, each "provisional detector", LLM-built, no expert judgment). `docs/todo.md` counts 206 of 500 rows done. The eight Stage-1 signals of `architecture.md` section 5.6 have each been measured at least once (D-118's list), every one provisional and LLM-built; since D-118 only MV-118 Step 2 was added to `main`.
  - **What stopped:** the loop made no progress from 2026-12-17 17:03Z to 2026-12-18 22:10Z. Supervised rounds 252 to 255 were recycled on `agy` quota errors and the supervisor halted (D-120). Four lanes were stranded: `A556` (MV-119 Step 2) with its results committed and not pushed, `A561` (MV-120 Step 2) after both rewrite arms, `A562` (OOD-05 Step 1) and `A563` (MV-122 Step 1) never started. No lease of this project was queued (D-102). The nightly run 50266821360 failed at `main` `68632e2b`: one test of MV-119 calls an interpreter path that CI does not have.
  - **Judgments by a person on the present scheme:** none. The last is D-084 (2026-12-13), an overall view of three sections under the old moves. MV-33's page (the old eight moves) was withdrawn as stale on 2026-12-15 (loop-manager handoff of that day; `review ls` shows the site as done). MV-43's page was frozen and built on MV-42's 5 roles and 4 marks and is held offline until MV-33's marks arrive (D-110 item 1). Since then D-112 widened the scheme, and D-119 fixed the production schema at 8 roles and 8 marks (MV-122) and ordered the one-shot `test_half` evaluation prepared (MV-123). So the only planned look by a person waits for marks on a withdrawn page, and would show a scheme that is no longer the candidate.
- **Priority check (D-009, D-039, D-050, D-102, D-110, D-118, D-119, D-120):** the order of D-118 stands and still gives the earliest feedback the loop can produce by itself: (1) finish the rescue wave (publish MV-119 Step 2, resume MV-120 Step 2, run MV-121 Step 2); (2) the public out-of-domain check (OOD-04 Step 2); (3) Track E wiring behind flags (RD-02 and LY-01, PR #1634); (4) the gate-readiness brief. One change: the brief of item 4 is not raised before a page for the present scheme exists (row MV-124 below), and the request to open `test_half` (MV-123 Step 2) goes to the operator together with that page, not before it.
- **Single biggest risk the loop can reduce now:** the production checkpoint (MV-122) and the one-shot `test_half` evaluation (MV-123) fix a scheme that no person has looked at since it was widened. `test_half` can be opened once. If the operator's look afterwards changes a category, the one test that cannot be repeated has been spent on the wrong scheme. The loop cannot supply that look; it can make it cost the operator 30 to 45 minutes at any moment by having the page built, audited and checked.
- **Decided (the planner's, D-031):**
  1. **Row MV-124** (`docs/todo-09-corpus.md`, `[A→H]`): MV-43's page is rebuilt for the 8 roles and 8 marks of MV-122's schema, on public OOD-01 text only (D-116), from stored labels, with no request to any model. Public text cannot show anything from MV-33's seven sections. The page is held offline: D-110 item 1 stands until the operator answers the item below.
  2. **MV-123 Step 2 is asked for only with the MV-124 page**, in one brief (D-118 item 4).
  3. **Recovery under D-120:** `A556` and `A561` are resumed and `A562` and `A563` started as Claude Code lanes (the latter two on Claude Opus 5.5, D-119), each from its unchanged packet with a note of its state. The nightly failure gets row LP-20 (`docs/todo-01-experiments.md`); it runs after MV-119 Step 2 is merged, because the failing test file is pinned by MV-119's freeze.
  4. **Residuals of PR #1637's review** (2 minor): an explicit `strong_model = "claude-fable-5-2"` line in `.agent/config.toml`, and D-120 item 1's wording on D-001 and D-008. Both go with the update of the supervisor's round prompt, which still names Codex first (a reviewed PR on a high-risk path, D-014).
- **Raised to the operator (dashboard item `MV-43-release`):** D-110 item 1 holds MV-43 offline until MV-33's marks arrive, and MV-33's page is withdrawn. May the refreshed scheme page (MV-124, public text) be shown without those marks, before `test_half` is opened? The planner recommends yes. Nothing waits on the answer except the showing itself.
- **Whose this is:** the planner's (D-031). **Unchanged:** I1–I9, D-019, D-023, D-034, D-039, D-050, D-069, D-079, D-080, D-081, D-089, D-094, D-100, D-102, D-110, D-111, D-112, D-116, D-117, D-118, D-119, D-120, and strict locked private `test_half` isolation.
- **Overturn:** the operator any item; the loop manager any planner choice (D-031).

## D-122 — The development log is kept up to date as things progress (2026-12-18, operator ruling via loop-manager, 22:20Z; refines D-111 and LP-18)

- **Operator's words:** "Ensure log is kept up to date when things progress."
- **What the log is:** the static development log of LP-18 (`scripts/build_dev_log.py`, output in `output/dev-log`, shown through reviewserver with `--kind log`, D-111).
- **Observed when the ruling came:** the page was last built 2026-12-17 13:12Z and was behind `main`: MV-117 Step 2, MV-118 Step 2 and MV-120 Step 1 had merged since, and D-118 to D-120 were recorded.
- **Applied as (the loop manager's operational reading, delegated D-031; the mechanics may be changed for better ones, the aim not):**
  1. An LP-18 refresh lane is dispatched now, beside the analysis lanes, and `output/dev-log` is rebuilt after its merge (round 256: lane `R313/A565`).
  2. From now on, a round that merges an audited result, changes a gate or a milestone, or records an operator ruling also refreshes the log in that round, or carries the refresh lane into the next.
  3. `HANDOFF.md` states the log's build time and the last result it covers. A round that ends with the log behind `main` posts an `issue` note.
- **Unchanged:** D-113 (TL;DR in academic style, the length cap, zero private text), D-111, D-023, I9.
- **Whose this is:** the aim is the operator's; the mechanics are the loop manager's (D-031). **Overturn:** the operator.

## D-123 — Round 256: how frozen runs are started when `main` or the queue tool differs from what the freeze assumed; MV-122 runs without the top-up; OOD-05 is repaired before any spend (2026-12-18, planner, supervised round 256 on `claude-fable-5-2`; delegated, D-031)

- **What happened:**
  1. The planner merged PR #1634 (RD-02/LY-01) before PR #1635 (OOD-04 Step 1). #1634 changes `analysis/redundancy_recap.py`, one of the 15 code files OOD-04's freeze pins, so on `main` at `e4f43d2b` `verify-freeze` reads "refused: code has changed since freeze.json". The audit of #1635 had checked `main` before #1634. The first Step 2 lane (`R313/A567`, pinned to the merge commit) was stopped 40 seconds after launch, before any lease or artifact.
  2. The ledger's evidence line for `R313/A559` says the planner re-ran `verify-freeze` on combined `main`. It did, and the outcome was that refusal: the line was written before the output was read, and `resolve` is terminal. This entry and a comment on PR #1635 (`issuecomment-7855550645`) are the correction.
  3. Frozen Step 2 commands of OOD-04, MV-121 and MV-122 give two `gq` claims as one quoted string (`-c "gpu.3090:1 cpu:4"`). `gq` takes one claim for each `-c` and rejects the string ("bad claim syntax"). `bash -n`, which the freeze audits ran, cannot see this. Lane `R313/A568` stopped on it with a blocked result, as its packet told it to.
  4. The D-034 audit of MV-122 Step 1 (PR #1638) found that `calibrate` fits temperatures and thresholds only on MV-84's out-of-fold predictions, so a checkpoint trained with OOD-05's public top-up would carry calibration from models that never saw it. The D-034 audit of OOD-05 Step 1 (PR #1640) found that MV-122's reader refuses OOD-05's output at seven points, and that OOD-05's count floors were fixed against a plan of 1,350 candidates where the public pool yields 837.
  5. The planner merged PR #1642 (LP-18 log refresh, review `ready-with-nits`) and only then ran its tests on combined `main`: 23 of 46 failed, because they assert the state of the live docs at the lane's base and two results had merged since. The merge was reverted the same hour (`8113ca25`); `main` was green before and is green after.
- **Decided:**
  1. **A freeze runs from the tree it pinned.** When a file that an unrun freeze pins has changed on `main`, Step 2 runs from a worktree at the freeze PR's audited head, the results record names that tree, and `main` is not merged into the branch. Before merging any PR, the planner checks whether it changes a file pinned by a freeze whose Step 2 has not run, and merges the freeze's Step 2 first or accepts this rule knowingly. OOD-04 Step 2 runs so (`R313/A568`, base `663c01a8`).
  2. **Claims as separate options.** A frozen command that gives several `gq` claims in one quoted string is submitted with the same claims as separate `-c` options and every other token unchanged; the results record lists this as a submission-form deviation. No frozen file changes. New freezes write one claim for each `-c`, and their audits check each claim against `gq`'s claim syntax.
  3. **Evidence after output.** A ledger evidence line is written only after the output it cites has been read.
  4. **MV-122 Step 2 runs the default path, without `--topup-dir`** (`R313/A570`, Claude Opus 5.5, D-119). D-119 made the top-up optional. A checkpoint that includes it needs its own freeze, with calibration from models trained with it and a reader for the rows OOD-05 really writes.
  5. **OOD-05 Step 1 (PR #1640) is not merged yet.** Its guards hold (public-only text, budget, secrets; audit `ready-with-nits`). It gets a bounded repair before any request is sent: count floors that the public pool can meet, and rows a section-level reader can take. Spend on the DeepSeek line stays 3.41 USD of 50.00.
  6. **Tests on the merge result before the merge, when `main` has moved.** When `main` has gained commits since a PR's base that touch what the PR's tests read (for the log builder: `docs/`), the planner runs the PR's targeted tests on a local merge with current `main` before merging. A merge that turns `main` red is reverted at once and the work reissued. Tests of the log builder state what the page must show with fixtures; the live build is checked for shape, caps and privacy only (`R313/A571`).
- **Whose this is:** the planner's (D-031). **Unchanged:** I1–I9, D-023, D-034, D-069, D-081, D-089, D-094, D-102, D-117, D-119, D-120, D-121, and strict locked private `test_half` isolation.
- **Overturn:** the operator any item; the loop manager any planner choice (D-031).

## D-124 — Round 257: what "published input format" means for FactCG (MV-125); OOD-05's count floors follow the pool (Planner Amendment 1); the first MV-124 page is not shown and is repaired by rule (Planner Amendment 2) (2026-12-19, planner, supervised round 257 on `claude-fable-5-2`; delegated, D-031)

- **What happened:**
  1. Lane `R313/A572` (MV-125 Step 1) stopped on its packet's stop rule before writing code. The authors' public repository (`github.com/derenlei/FactCG`, commit `41f18541`) builds the instruction prompt in two places that differ by one character: training writes the options as `- Yes` and `-No`, inference as `- Yes` and `- No`. With the local tokenizer the two give different input ids. The model card gives no format. So "the published input format" of row MV-125 named two things.
  2. D-123 item 5 held OOD-05 Step 1 (PR #1640) for a bounded repair before any request: its count floors were fixed against `1,350` planned role candidates where the public pool yields `837`, and MV-122's reader refuses its rows at seven points.
  3. The D-023 audit of the MV-124 page (PR #1644, `issuecomment-7857621721`) read `needs-fix`: builder, freeze and browser checks hold, but 3 of the 4 arXiv sections shown have dropped formulas, all 4 examples of one role are damaged, and `15` of `47` highlights fail a well-formedness rule. The record says the rule was fixed "before any count", and one lease had printed label counts `42` minutes earlier. The lane's own Amendment 1 (the number of examples joined the parameter grid) was made from counts only.
  4. Two D-023 audits and two lanes pointed out that every packet header names the round's base (`bbc5b9d2`, 2026-12-04) while the spec under it pins the lane's own base.
- **Decided:**
  1. **MV-125: the published format is the call the authors' own scorer makes.** Primary arm: the inference template (`- No`) through the direct tokenize form of the authors' inference code: one sequence, the document or premise first and the claim second, truncation `only_first`, maximum length `2048`, score `z1 - z0`. The summary verdict of the row is read from this arm. The training template (`-No`) is a second, frozen sensitivity arm with the same control check, and one more verdict axis says whether the two templates agree. No chunking and no new dependency: the premise is the unit MV-115 and MV-121 already score, and `score` stops unless `0` prompts exceed `512` tokens and every premise has at most `550` words; that the authors' sentence re-joining is not reproduced is named as a residual. The control check is shown for three calls (plain pair, inference template, training template). Taken as the lane recommended.
  2. **OOD-05, Planner Amendment 1 (pre-run).** The role count floors follow what the pool yields: with `n` the role candidates in the manifest, `min_role_accepted = max(250, ceil(500 * n / 1350))` and `role_head_floor = max(20, ceil(40 * n / 1350))`, the ratio capped at 1; at `n = 837` they are `310` and `25`. Six of eight heads at the floor, acceptance `0.60`, coverage `0.95`, every integrity rule, the budget, the prompts, seeds and strata are unchanged. The mark floors are unchanged: marks do not enter the gate, and a head that cannot reach its floor is masked (with `55` certainty-cue candidates in `11` documents, `epistemic_certainty` probably will be). The dataset is written in the section-level row format MV-122 froze and is tested against MV-122's own reader; `boosted`, which is not a head of MV-122's schema, stays in a per-sentence audit file. The version becomes `v2` and the freeze is taken again; a D-034 re-audit comes before any request. **What was known when this was fixed:** the audit's input-side counts (`837` candidates, the fill of each stratum, `1,016` requests, an estimate of `5.50` USD) and no reply of any judge. The lower bounds `250` and `20` are the planner's: below them a top-up set is not worth a freeze of its own.
  3. **MV-124.** Amendment 1 is accepted with a note (counts only, committed before its grid ran; the review came after the build). The first build is not shown to anyone. **Planner Amendment 2**, fixed by rule before the lane looks at pool text again: a section is passed over if any sentence as shown has whitespace before `, . ; : )` or `(` before whitespace or `)`; an example has at least 8 words (D-047 rule 2), does not start with a lowercase letter or `(`, ends in `.`, `?` or `!` and not in an abbreviation; each section carries title, URL and licence; the parameter rule is unchanged; a candidate left without examples means a blocked result, not a relaxed rule. The record is corrected on the order of events, the `epistemic_certainty` bubble says what labels stand behind that head in MV-122, and the first screen says how to answer. A limit of the shared template (a name running under the status pill) is reported and not patched. The repair is built in a new private folder and gets a fresh D-023 read.
  4. **A PR merges once.** When an audit reads `needs-fix` on one part of a PR and sound on the rest, and the repair will change a record the PR carries, the PR is not merged in part: it waits for the repair and its re-audit. PR #1644 waits so.
  5. **Row LP-21** (`docs/todo-01-experiments.md`): `round.py assign` writes the lane's pinned base into the packet header.
- **Whose this is:** the planner's (D-031). **Unchanged:** I1–I9, D-023, D-034, D-069, D-079, D-080, D-081, D-094, D-102, D-110, D-117, D-119, D-120, D-121, D-122, D-123, and strict locked private `test_half` isolation.
- **Overturn:** the operator any item; the loop manager any planner choice (D-031).

## D-125 — Round 257, second part: a wrong premise in row LP-20 corrected; MV-125's length bound is the authors' own; one more example rule for the MV-124 page (Planner Amendment 3); what waits on what (2026-12-19, planner, supervised round 257 on `claude-fable-5-2`; delegated, D-031)

- **Observed:**
  1. Lane `R313/A573` (LP-20) measured that row LP-20 and D-121 item 3 state a premise that is false: MV-119's freeze pins `18` modules under `experiments/` and no test file, and `verify-freeze` reads `ok = true` on the tree with the edited test. The planner's packet had dictated a note for MV-119's record saying the opposite. The lane wrote what it measured and said so; the independent review of PR #1646 confirmed each sentence.
  2. Lane `R313/A572` (MV-125 Step 1) froze the stop of D-124 item 1 ("`0` prompts exceed `512` tokens") and named as a residual that MV-115's hypotheses are joined claim paragraphs and the template adds tokens: Step 2 could refuse, without a score, for a reason the ruling itself had put there.
  3. Lane `R313/A566` (MV-124, repair 1 under Planner Amendment 2) reported that `4` of the `51` highlighted sentences of its second build begin with a citation number, two of them the second half of a sentence the pool's splitter cut. Rule (b) of Amendment 2 tests a lowercase start and `(`, where D-047 item 1 asks for an uppercase letter or an opening quote.
  4. The review of PR #1647 (development log), finding 1: the builder calls any open row with a record that is not a results record "Step 2 running or queued". That becomes false of MV-124 once PR #1644 merges its page record.
  5. The D-034 re-audit of OOD-05 Step 1 (PR #1640, `ready-with-nits`), finding M1: the section-level rows put up to `2,250` of OOD-01's `3,360` evaluation sentences into a trainer's input as unlabelled context.
- **Decided:**
  1. **LP-20.** The lane's wording in MV-119's record is confirmed. The clause of D-121 item 3 "because the failing test file is pinned by MV-119's freeze" was wrong, and row LP-20 is corrected. For packets: a sentence the planner takes from a row is a premise to be checked, and a lane that measures it false writes what is true and says so in its result, as `A573` did.
  2. **MV-125 (amends D-124 item 1, before the audit, from the lane's residual alone; no data read).** `score` refuses only if a prompt of either template exceeds `2048` tokens, the authors' own maximum. Prompts over `512` tokens are counted for each row and call and reported beside the verdicts; no verdict rule reads the counts. The `550`-word rule for a premise stays. Batches are bounded by size. The freeze is made again (version `v2`) and the D-034 audit reads the amended head.
  3. **MV-124, Planner Amendment 3 (before the second audit, from the lane's reported counts alone).** An example sentence starts with an uppercase letter or an opening quotation mark, and the sentence before it in its section does not end in one of the abbreviations of Amendment 2 (b). Nothing else changes; a candidate left without examples means a blocked result. The third build has its own folder and page name; the first two are never shown. What no rule removes (cut sentences that are shown and not highlighted, footnote lines, underscores for italics, headings made by the pool's sectioning) is counted in the record, and the audit judges whether it matters.
  4. **PR #1644 does not merge before the development log's builder names MV-124 for what it is** (row LP-18, lane `R313/A574`).
  5. **OOD-05.** The freeze `v2` stands and is merged. Until its Step 2 has run, nothing that touches `experiments/d117_ood02_deepseek_tiebreaker.py`, `service/network_guard.py` or its own module merges (D-123 item 1). A checkpoint trained on this set has seen evaluation sentences of OOD-01 as context, so its OOD-01 score is context-exposed: the top-up freeze that D-123 item 4 requires either drops the `162` sections that hold evaluation sentences or accepts the exposure and states it.
- **Whose this is:** the planner's (D-031). **Unchanged:** I1–I9, D-023, D-034, D-047, D-069, D-079, D-080, D-081, D-102, D-110, D-119, D-120, D-121 (but for the clause corrected in item 1), D-122, D-123, D-124 (but for the stop amended in item 2), and strict locked private `test_half` isolation.
- **Overturn:** the operator any item; the loop manager any planner choice (D-031).

## D-126 — Round 258: what the one-shot `test_half` evaluation is measured against (MV-123), and what "locked" has meant for `test_half` (2026-12-19, planner, supervised round 258 on `claude-fable-5-2`; delegated, D-031)

- **What happened:** lane `R313/A578` (MV-123 Step 1, Claude Opus 5.5) stopped before writing code, as its packet told it to, with a blocked result (`.agent-runs/R313/incoming/A578-1.json`; the lane read tracked code and records only and hashed three private files as raw bytes). It measured four things:
  1. **There is no single prompt set behind MV-122's training labels.** The packet asked for a `test_half` reference built by "the same readers, prompts, schema and agreement rule that built MV-122's training labels". MV-84's table, which MV-122 trained on, pools four batches (`6,037` sentences) read under three schemes: D-112 v2 (MV-64, `1,220` sentences, `20.2 %`), v3 (MV-67 and MV-78, `3,616`, `59.9 %`) and v4 rolled up to v3 (MV-73, `1,201`, `19.9 %`). The role prompt differs in all three; the prompts of the seven passing marks are identical in v2 and v3 and partly different in v4; the definition behind `epistemic_certainty` differs in all three.
  2. **`test_half` has been read before.** MV-42 (done, 2026-12-14) had two readers label set 1 (`1,501` sentences, `29` documents) and set 2 (`1,001` sentences, `22` documents) of MV-40's test order, and MV-63 diagnosed MV-42's outcome when the D-112 schemes were written. The planner checked the counts on row MV-42. The half has never been used to train or calibrate a model, and MV-122's id check shows no overlap; but `2,502` of its sentences have been read by models, and what was learned from those readings shaped the schemes.
  3. The packet did not say which sentences of the `29` documents are scored, nor which file holds their text.
  4. "The statistic and the bars MV-84, MV-90 and OOD-01 used" are three different rules.
- **Decided (before any code of MV-123 exists; nothing of `test_half` was opened to decide it):**
  1. **The one-shot evaluation is OOD-01's protocol applied to `test_half`, with MV-122's bundle in the place of MV-84.** OOD-01 is the one audited evaluation of this model family on documents it was not trained on, so the two readings can stand side by side. The reference is built by the D-112 v3 dual-reader closed-labelling pipeline as OOD-01's Step 2 ran it (readers `gemma-26b` and `qwen3.8-27b-hq`, its agreement rule, its completeness mask, its relabel subset), pinned by hash and restricted to MV-122's schema. It is described as the scheme behind `59.9 %` of the training labels, not as "the prompts that built them".
  2. **Sentences scored:** OOD-01's plan (non-overlapping stretches, `84` evaluation sentences for each document, a seed fixed in the freeze), drawn in Step 2. **Primary population:** the planned sentences MV-42 did not read. All planned sentences are reported beside it as a sensitivity reading. Fewer than `1,000` primary sentences with an agreed role reads `underpowered`.
  3. **Verdicts:** OOD-01's own rules for roles and for the seven passing marks, unchanged, with the bundle's calibrated thresholds and the reading at `0.50` beside them; MV-90's error rates are reported and read by no rule. `epistemic_certainty` stays outside every summary verdict and is read twice, against the v3 definition (`boosted`) and the v4 definition, each named at its figure. The points bound into row MV-123 by the audits of MV-122 stand.
  4. **Wording from now on:** records say that `test_half` was never used for training or calibration, and say what of it has been read (MV-42); they do not call it "untouched" or "unread". Earlier records are not rewritten; this entry is the correction.
  5. Lane `A578` is cancelled and the row reissued as `R313/A582` with items 1 to 3 as its requirements. Step 2 stays the operator's (D-119, D-121 item 2); the gate-readiness brief shows this design before the question is asked, so any item here can be changed at no cost until then.
- **Not consulted:** the global rule names an outside advisory model for evaluation design; its quota is exhausted until 2026-12-21 (D-120). The strong-model D-034 audit of the freeze reads this design.
- **Whose this is:** the planner's (D-031). **Unchanged:** I1–I9, D-023, D-034, D-069, D-081, D-089, D-110, D-116, D-119, D-120, D-121, and the rule that nothing of `test_half` is read before the operator's word.
- **Overturn:** the operator any item; the loop manager any planner choice (D-031).

## D-129 — MV-123's verdicts are read on every planned sentence; the sentences MV-42 did not read stand beside them (2026-12-19, planner, supervised round 258; delegated, D-031)

*(Placed beside D-126, which it amends. D-128 is reserved for PR #1660.)*

- **What happened:** lane `R313/A582` measured from counts in tracked records alone that D-126 item 2's primary population (planned sentences MV-42 did not read) would hold about `1,035` sentences and need about `1,530`, so the single run would very likely read `underpowered`. The independent D-034 re-audit of PR #1655 (`claude-opus-5-5`, `issuecomment-7862871883`) confirmed it with its own simulation (`977`; none of `200` sets reached the floor). Nothing of `test_half` was opened for either estimate.
- **Decided (replaces D-126 item 2's primary population; its plan of `84` sentences for each document stands):**
  1. Primary is **every planned sentence**. The floor of `1,000` agreed roles and OOD-01's three rules read it.
  2. The unread sentences, the read ones, and both main readings without MV-33's documents are reported beside it in full. The three rules are also shown on the unread sentences, without the floor, and no summary reads them.
  3. The contrast read minus unread is taken for the model's role kappa and for the kappa between the two readers. If the lower end of either interval is above `0`, the caution `read_sentences_score_higher` is quoted with every verdict. Differences under about `0.06` cannot be seen.
- **Why:** MV-42 gave the model no training label and used other readers; what it can have shaped is the scheme, which the contrast tests as far as the data allow. Expected half-width of the role kappa's interval about `0.034` on `29` documents, against about `0.048` on `17` with a lower floor. A plan drawn only from unread text would lose about `11` short documents and leave OOD-01's plan.
- **Who was asked:** the lane and the auditor recommend this option independently of each other, both on Opus; the Fable limit is out, and a one-shot design is not left waiting for it.
- **Whose this is:** the planner's. The freeze is taken again (`v3`) and audited again before the operator is asked to start the run. **Unchanged:** D-126 items 1, 3, 4 and 5, D-119, D-121, and the rule that nothing of `test_half` is read before the operator's word.
- **Overturn:** the operator any item; the loop manager any planner choice (D-031).

## D-130 — The scheme page may be shown if the whole task takes at most 15 minutes; `test_half` stays closed (2026-12-19, operator ruling via loop-manager, 07:44Z)

*(Placed beside D-126 and D-129, which it answers. D-128 is reserved for PR #1660.)*

- **Asked:** may the scheme page of row MV-124 be shown (open item `MV-43-release`)? **Operator's words:** "As recommended. Make it max 15 minutes".
- **Ruled:**
  1. **Yes, the page may be shown, and the whole task, reading and answering, takes at most 15 minutes.** The third build (`scheme-public-r313-c`, `2,621` words, `60` examples, 30 to 45 minutes) is not shown. D-110 item 1's hold is lifted for the short page only.
  2. **`test_half` is NOT authorized.** The operator waits until they have seen the short page and MV-123's new freeze has passed its audit. This entry authorizes nothing of MV-123 Step 2.
  3. **The formal gate runs** of section 3 of `docs/gate-readiness-brief-r313.md` stay on hold.
- **How the page is shortened (planner, on the loop-manager's proposal, D-031; fixed before the build):** whole arXiv sections only, `1,000` to `1,200` words in all (`6` of the `9` doubtful examples of the third build stand in its two Gutenberg sections); at most `2` examples a label; one question a label, with "Keep" as the quick answer; each definition in one plain sentence, the full wording behind a click; all `16` labels and the dropped `scope_or_limitation` covered, those without an example by definition only. Sections and examples are chosen by a rule committed before any count. **Time estimate:** every word shown without a click at `200` a minute, plus `15` seconds for each question; the build refuses above `13` minutes, which leaves `2` in reserve.
- **Before the operator gets a link:** an independent D-023 audit on Opus, then the loop-manager's own look in a browser. Nothing is linked live before that.
- **Unchanged:** D-100 (the answers are a touchpoint, not ground truth), D-079, D-080, D-119, D-121 item 2, I9. **Overturn:** items 1 to 3 the operator; the page's rule the loop-manager (D-031).

## D-131 — One table names the model of every loop role; the planner reaches Fable only through `fable-consult` (2026-12-19, operator ruling; PR #1662)

- **Ruling (operator's words):** "the manager should be opus and it may consult fable deliberately and round planner shall be opus and the incremnets shall be done by opus or sonnets. watch and arbitrary stuff with sonnet or haiku. Similar rules for agy and codex."
- **Builds on:** D-127 (name every model) and D-128 (when Fable may be used). Neither is changed.
- **How it is kept (Reconcile-loop session's design):**
  1. `[supervisor.models.<harness>]` in `.agent/config.toml` lists the models of each role; the first is the default. The supervisor refuses a planner model outside it, and `scripts/loop_models.py run` starts lanes on it.
  2. Fable is denied as an Agent parameter. The planner's one way to it is the `fable-consult` agent, for D-128's two cases; lanes started through `loop_models.py` cannot start that agent. The supervisor's own stuck round on `strong_model` (D-128) stays.
  3. After each round the supervisor posts one `issue` naming any model outside the table, from Claude and Codex transcripts. `agy` and `opencode` sessions are not checked.
- **Side effect:** `.claude/settings.json` now sets Opus for every Claude session in this repository, the operator's own included.
- **Row LP-22:** settles (1), the launch example in `plan-round.md`, and (2), what a passed `--model` does. (3), (4) and the check over all launch examples stay open.
- **Overturn:** the operator.

## D-132 — The label definitions are closed before any more downstream work (2026-12-19, operator ruling via loop-manager, 07:50Z; the round's design by the planner, D-031)

*(Placed beside D-130, whose page it postpones. D-128 is reserved for PR #1660 and D-131 for PR #1662.)*

- **Operator's words:** "Are the role / mark definitions now strong, precise and clear enough? Are we frozen on them? we should not focus on downstream if that is still open."
- **Answer from the records: no, they are still open.**
  1. The wording MV-122 was trained on (`experiments/d112_v3_scheme.py`) contradicts itself: `report_finding_or_observation` takes in "or cited empirical work" and `describe_method_or_procedure` "or a cited study's protocol", while `provide_background_or_context` is reserved for external prior literature. D-117's advisory named this in its section 1(c).
  2. The advisory's tie-breaker rules reached the cloud judge's prompt (OOD-02) and, through it, OOD-05's `639` public top-up labels. They never reached the two local readers or the discovery rows. **So the top-up and the discovery rows follow two different role wordings.**
  3. Agreement of the two readers: `define_or_classify` `0.540` (MV-67) and `0.588` (MV-78), background `0.509` and `0.576`, all roles `0.613` and `0.653`; `0.599` on public text (OOD-01). The larger and later MV-78 is better than MV-67, but the same two roles stay under `0.60`.
  4. `epistemic_certainty`: the `0.46` on public text was measured with the old `boosted` wording. The new wording has passed twice on private text, `0.693` (MV-71) and `0.713` (MV-73), and was never read by the two readers on public text. Most training rows still carry the old wording.
  5. No person has looked at the scheme.
- **Ruled:**
  1. Closing the definitions is the top priority. No new downstream work that depends on the scheme starts before that. Running lanes finish.
  2. One definition round (row MV-127), frozen before it runs (D-034): contradictions removed, the 1(c) rules applied, `define_or_classify` and `epistemic_certainty` kept, reworded or dropped. The seven strong marks stay word for word. Both local readers read the new and the present wording on the same sentences, none of them used to write the wording. The pass bar and the limit on rewording rounds are fixed beforehand.
  3. The 15-minute page (D-130) is built with the resulting wording, so the operator looks once. Then the scheme is frozen by decision. Relabelling and retraining follow only where the wording changed.
  4. MV-123 Step 2 stays unauthorized and its freeze waits for the final wording.
  5. One bounded strong-model consultation on the wording is allowed. Fable's limit is out, so it runs on Opus (D-127). Reason on record: a critical question with much downstream.
- **Held until the scheme is frozen:** product wiring of the role and mark models; rescues for G-05 to G-08; OOD-07; any retraining or new labels under the present wording; the merge of MV-123's freeze (PR #1655); showing or auditing a page with the present wording.
- **Running, left to finish:** A582 (MV-123 freeze v3; kept as a branch, rebuilt on the final wording), A585 (MV-126 Step 2; its answer holds for the present labels only, and item 2 above limits what it can say), A586 (MV-124 page; its builder is kept, its page is not shown).
- **Judged independent of the scheme:** loop and tooling rows (LP-22, PR #1660, PR #1662) and the development log. OOD-07 scores repetition and reads no role label, but the ruling names it, so it is held.
- **The end is built in (planner):** at most two wording rounds, the second on fresh sentences. A label that still fails after the second is merged, dropped or shown as weak by a rule fixed in the freeze. No third round without the operator.
- **What agreement cannot show:** two models can agree and both be wrong. MV-71 also warns that a wider rewording can lower agreement (`-0.022` overall). The freeze needs a check against that.
- **Unchanged:** D-079, D-080, D-100, D-126, D-129, I9. **Overturn:** the ruled items the operator; the round's design the loop-manager (D-031).

## D-133 — How the definition round is run: three wordings, eight roles, `epistemic_certainty` as a word list, and an end in every case (2026-12-19, planner, supervised round 258; delegated, D-031; under D-132)

- **Basis:** the one consultation D-132 allows (Opus), tracked by lane A587 as `docs/discovery/mv127-wording-advice-r313.md`; advisory, LLM-built, no reader model was run for it.
- **Decided for the freeze (row MV-127, lane A587):**
  1. **Three wordings on the same sentences, roles only.** P: the present one. M: the contradictions removed and D-117's 1(c) rules added, nothing else. C: the advice's full wording, shorter, with a few sentences beyond 1(c). The advice had M only delete the two clauses; the ruling asks for the 1(c) rules in any case, so M carries them. M is also what is frozen if nothing better passes.
  2. **The eight roles stay.** No ninth role for signposting: "background and `signposting_or_metadiscourse`" gives the same label without one, and MV-73 is no evidence for the split (MV-78 read the present wording higher on other fresh text, `0.576` against `0.553`).
  3. **`define_or_classify` stays.** With one wording it read `0.540`, `0.588` and `0.643`: borderline, not broken.
  4. **`epistemic_certainty` goes as a trained mark and becomes a fixed word list**, unless the re-read meets three conditions fixed in the freeze. Its `0.693` and `0.713` rest on `13` agreed cases in about `2,400` sentences.
  5. **Bar:** all roles together at least `0.60` and not more than `0.02` worse than the present wording, with guards against collapsed labels and against both readers being wrong together (human-labelled public abstracts, a rule check). At most two rounds; every outcome ends in a frozen wording.
- **Expected, said beforehand (the adviser's estimate):** the whole passes in about 3 of 4 cases, background alone in about 1 of 4. A weak background label that is shown as weak is the likely end.
- **Cost if any role wording changes:** roles of all `6,037` discovery rows and the public evaluation rows are read again, then the role models are trained again. The discovery rows were read under three role wordings, so one re-read mends that too.
- **Not equally strong:** of the seven marks the ruling leaves alone, `cites_source` read `0.520` and `comparative_or_contrastive` `0.592` in MV-78. They stay word for word; the page must not call all seven equally firm.
- **Overturn:** the loop-manager (D-031).

## D-127 — Every round, lane and subagent names its model; Fable only where it is chosen (2026-12-19, operator ruling via loop-manager, 06:06Z)

- **Ruling (operator's words):** "Ensure we are not using fable nondeliberatly in the loop."
- **Context (observed 2026-12-19 06:06Z, from the session transcripts since 2026-12-18 22:10Z):** normal rounds 257 and 258 and most Claude lanes ran on `claude-fable-5-2` although D-014 gives them the default model. They were started without `--model` and inherited the user's own default, which was Fable. Only lanes started with `--model claude-opus-5-5` ran on Opus. The Fable limit was reached at 04:27Z (resets `2026-12-25 14:00 UTC`): lane `A575` and the audits of PR #1652 and PR #1655 stopped on it, and round 258 stood still until the loop-manager moved it to Opus at 06:06Z.
- **Changed:**
  1. The supervisor passes `--model` on every Claude round: `[supervisor] default_model` (`claude-opus-5-5`) for normal rounds, `strong_model` for diagnosing and strategic ones. The round prompt gives lanes the same default and asks for a named model in each Agent call whose agent type does not pin one.
  2. Until the Fable limit resets, `strong_model = "claude-opus-5-5"`, also for D-014's high-risk reviews and the strong-model audits. Each audit record names the model that ran it. This is the loop-manager's interim choice, not the operator's words.
  3. The round prompt's "Executor lanes run on Codex" is replaced by D-120's rule, which settles the debt D-120 recorded.
- **Unchanged:** which rounds and reviews are strong-model work (D-014). After the reset, whether they return to Fable is the operator's: set `strong_model` in `.agent/config.toml`.
- **Overturn:** the operator.

## D-128 — Fable only for a badly stuck loop or a critical question; nothing scheduled (2026-12-19, operator ruling via loop-manager)

- **Ruling (operator's words):** "We do not need daily strategic rounds / pre-planned scheduled fable rounds. Fable to be used when the loop gets badly stuck and doesnt know how to proceed and/or when there is an epistemic or fundamentally critical question / open design decision related to the project which affects much downstream."
- **Supersedes:** D-014. Also the model named in D-023 and D-034: their audits and freeze reviews stay independent and stay required, but run on the default model. An open row that says "strong-model audit" means that.
- **Changed (loop-manager's reading of the ruling):**
  1. The daily strategic round is removed from the supervisor.
  2. A diagnosing round runs on the default model. Only when it leaves the breaker tripped, or itself asks to halt, does one round run on `strong_model`; if that fails too, the loop halts for the operator. There is no second strong-model round until main has advanced. So a planner's halt request can now take one round more than before. A reached goal or an owed operator decision never leads to a strong-model round.
  3. For a critical question the planner may make one bounded strong-model call, with a one-line reason in the record. If the Fable limit is out it uses Opus and does not wait.
  4. "Never for reviews, audits, lanes or fixers" is the loop-manager's reading of the two cases the operator named, not the operator's words.
- **Interim:** `strong_model` stays `claude-opus-5-5` until the Fable limit resets (`2026-12-25 14:00 UTC`) and until the supervisor no longer waits out a usage limit in a stuck round: today such a round would wait for the reset instead of continuing on the default model. Then the line is removed from `.agent/config.toml`. This settles the question D-127 left open.
- **Also recorded:** in the operator's global agent rules, for all projects.
- **Overturn:** the operator.

## D-134 — Two of the seven "strong" marks join the definition round as candidates: `cites_source` and `comparative_or_contrastive` (2026-12-19, planner, supervised round 259, on the loop-manager's correction; delegated, D-031; narrows D-132 item 2)

- **The correction (loop-manager):** "leave the seven strong marks alone" was the loop-manager's own premise and the records do not support it for all seven. The `0.76` to `0.93` figures are the trained model against agreed labels, not reader against reader.
- **Reader against reader, present wording (Cohen's kappa, two local models, LLM-built; no person judged a label):** `cites_source` `0.694` (MV-67), `0.617` (MV-73), `0.520` (MV-78), `0.887` on public text (OOD-01). `comparative_or_contrastive` `0.631`, `0.475`, `0.592`, `0.598`. `evaluative` `0.626` (MV-67), `0.648` (MV-78), `0.597` on public text.
- **Why the second reader (Gemma) marks `cites_source` twice as often on private text** (planner, counts by code on the stored labels of MV-67, MV-78 and OOD-01; no sentence was read or shown):
  1. **Not internal standards or document numbers.** Of its `288` one-sided yes in MV-78, `0 %` hold a bracket reference, an author and year or a standard's number; `6 %` hold a document code (`7 %` of the agreed yes, `3 %` of the agreed no). Words for a supplier, client or laboratory: `5 %`, as in the agreed no (`6 %`).
  2. **`70 %` show no sign of a source that the count looks for.** `58 %` hold only some capitalised name, but so do `44 %` of the agreed no, so organisations named without a citation may explain a part and are not shown to be the cause.
  3. **Not carried over from a cited neighbour.** They stand beside an agreed yes less often than chance (`0.115` against `0.161`); they gather weakly among themselves (`0.552` against `0.481`).
  4. **Public text hides the weakness:** `78 %` of its agreed yes hold a formal citation, `22 %` in MV-78. The mark is firm where citations are formal and weak where they are not.
- **`comparative_or_contrastive`:** the same lean in all three sets. Only `12` to `20 %` of Gemma's one-sided yes hold a comparison word ("than", "compared", "whereas", "unlike"), against `46` to `53 %` of the agreed yes; `23` to `31 %` hold only a contrast word such as "however" or "but" (about `10 %` of the agreed no).
- **Decided:**
  1. **Both join round 1 as candidates**, each with one new wording (N) beside the present one (P), on the same sentences, readers and batches. N adds only the rule that answers the cause. `cites_source`: the source must be named in this sentence as the origin of the statement; a name that is only the subject, and a fact without its source, are no. `comparative_or_contrastive`: both sides must stand in this sentence; "however", "but" or "although" alone is no.
  2. **One attempt, no second round.** MV-71's stricter texts for both marks brought no gain (`-0.019`, `-0.011`), but neither named these causes.
  3. **The present wording is the default.** N replaces P for a mark only if all hold: kappa under N at least `0.60` with the lower end at least `0.50`, pooled; the lower end of N minus P above `0`, pooled; N minus P above `0` on the private sentences; the lower end of N minus P above `-0.02` on the public ones; the agreed yes under N at least `0.75` of those under P; both readers at least `85 %` right on the mark's synthetic sentences. Otherwise P stays word for word and its weakness is stated.
  4. **The other five stay word for word.** `evaluative` in particular: tightening it cost `-0.072` in MV-71. Its `0.597` on public text is stated.
  5. **The page and every later record** give each mark its reader-against-reader figure, and do not call all seven equally firm.
- **If N wins for a mark:** that mark is read again on all training and evaluation rows, with the role re-read. The operator sees the wording on the page before the scheme is frozen (D-132 item 3).
- **How it reaches the freeze:** as Planner Amendment 1 to lane A587, after its first result and before the D-034 audit and the merge. No sentence will have been read by a reader by then.
- **Limits:** the cue counts are word patterns, not judgments; that a sentence shows no listed sign does not prove that Gemma is wrong.
- **Overturn:** the loop-manager (D-031); the operator for D-132.

## D-135 — One candidate mark, `states_own_conclusion`, is tested before the scheme is frozen; no present label is dropped for want of a place (2026-12-19, planner, supervised round 259, on the loop-manager's proposal; delegated, D-031; under D-132)

- **The operator (via loop-manager, 2026-12-19)** finds every present role and mark appropriate and asked whether there are clear gaps. A bounded read-only Opus review, reported by the loop-manager, found one worth testing.
- **The gap:** `report_finding_or_observation` holds both what was measured and what the author argues for (about `37 %` of MV-78's sentences, mean of two local readers). D-024 asked for "conclusion asserted as settled" beside observed fact.
- **For and against, from the records (LLM-built):** MV-27's two readers agreed on the old role `conclude` at `0.741` and `0.717`, under another scheme in which it also covered recommendations. Redrawing that line gave no shown gain (`0.675` against `0.671`). Inferred against observed was parked as a probe measure.
- **Decided:**
  1. **A mark, not a ninth role.** The eight roles and D-133 item 2 stand. A claim the work argues for keeps the role finding; the mark says that it is argued.
  2. **Definition:** the sentence states something the author inferred, interpreted or argues for, beyond what was directly measured, recorded or cited. **Question:** does it assert a conclusion of this author that a reader could accept the data and still dispute? A hedged conclusion is yes. No: a bare recommendation, a conclusion that belongs to a cited source, a measured or computed value, a description of method.
  3. **Its own row and freeze (MV-128), apart from MV-127:** round 1's sentences reused by hash, run after that round's requests, no part in its pass rule, no change to lane A587.
  4. **Bar, all must hold:** kappa at least `0.60` with the lower end at least `0.50`, pooled, with private and public reported apart; agreed yes at least `3 %` of the sentences; both readers at least `85 %` right on synthetic sentences; not mostly a copy: for `evaluative` and for `causal_or_explanatory` alike, under `80 %` of its agreed yes also carry that mark, and kappa between the two agreed marks is under `0.60`. Both marks are read with their present wording on the same sentences for this.
  5. **One attempt.** If any condition fails or cannot be computed, the scheme is frozen without it.
  6. **If it passes,** it goes on the operator's page for their decision. Nothing is trained on it before that.
- **Not now:** aim or problem statement, and stated grounds (a check across sentences), are kept as later rows MV-129 and MV-130. Assumptions and requirements get no row.
- **`epistemic_certainty`:** D-133 item 4 replaces the trained mark by a word list and so keeps its place, which fits the operator's view. The page says so.
- **What this does not change:** a label that fails its agreement bar is still handled by the rule of D-132; any merge or drop is shown to the operator as such.
- **Overturn:** the loop-manager (D-031); the operator for the scheme.

## D-136 — Two later uses of a widening window: the grounds of a claim first, hard role and mark cases second (2026-12-19, planner, supervised round 259, on an operator idea via the loop-manager; delegated, D-031; not before the scheme is frozen, D-132)

- **Operator's words:** "The system could also label with sliding window of single to multiple sentences when no good agreement / confidence cannot be achieved". For stated grounds the operator points out that the answer often depends on several sentences.
- **Decided: both are kept as later rows; nothing starts now and MV-127 does not change.** Order: MV-130 first, after the scheme is frozen, then MV-131.
  1. **MV-130, grounds of a claim by a widening window.** It starts only from claims: sentences with `states_own_conclusion` if MV-128 passes, otherwise the best claim signal there is. The search goes sentence, neighbours, paragraph, section, and stops at the first that holds the grounds. Output: grounds here, grounds nearby with the sentences named, or none found. The unit judged stays the claim. **The definition of "grounds given" comes first:** EP-43's two critics agreed at `0.597` on three answers but at `0.413` on given or not given. Claims whose named grounds were removed are part of the test: in EP-43 that changed `0.701` of one critic's answers against `0.103` for other removed units; the other critic read "not decided".
  2. **MV-131, the window as a fallback on hard cases.** Only where the readers differ or the model's confidence is low: the question is asked again on two to four sentences and the answer is given back to each sentence. MV-26 found no gain from segments used everywhere (`0.647` against `0.654` for single sentences, under an older scheme), and role readers already see the whole section, so context alone is not new; the fallback on hard cases is untested. **Two controls:** the same hard sentences asked again without a window, and a judge that took no part, a held-back reader or checked labels, because asking only the disagreements again raises agreement by itself. "Two functions" is an allowed answer.
- **Overturn:** the loop-manager (D-031).

## D-137 — MV-131 goes from section to paragraph to sentence, and may say "present here, not located"; MV-130 searches in the same order (2026-12-19, planner, after supervised round 259, on an operator refinement via the loop-manager; delegated, D-031; refines D-136, not before the scheme is frozen, D-132)

- **Operator's words:** "Chapter->paragraph->sentence. E.g. when chaper / paragraph contains certain marks or labels then those should be found from the sentences. If no specific sentence contains reliably then sliding window of multiple should be applied dynamically."
- **Decided for MV-131 (a later row; MV-127 and MV-128 do not change):**
  1. Ask for each section, then for each paragraph, which roles and marks are present.
  2. For each one present, locate the sentence that carries it. If no single sentence does so reliably, widen to 2, 3, then 4 neighbouring sentences inside the paragraph and keep the smallest group that does.
  3. If none does, store "present in this paragraph, not located". No sentence label is forced.
  4. A mismatch between levels (paragraph yes and no sentence, or a sentence yes and paragraph no) is a trigger for a second look, beside reader disagreement and low confidence.
- **For MV-130:** whether grounds are present is asked in the same order, section, paragraph, sentences; what is reported is the smallest group of sentences nearest to the claim, "present, not located", or none found.
- **The paragraph answer is no safe anchor by itself.** Two readers agreed on paragraph zones, another label set, at `0.515` (MV-16) and `0.5836` (ZP-01). "Makes a substantive claim" was yes for `95` to `100 %` of the paragraphs in MV-103 (selected candidates from MV-99's funnel, not a plain sample), so a presence question helps only where the label is absent from many paragraphs. A reader told that a label is present may find one anyway.
- **Test, in two steps:** first, for each label, the readers' agreement on paragraph presence and how often it is yes. Only labels that agree better there than on sentences, and are not nearly always yes, go on; both limits are fixed in the freeze. Then the hierarchy against plain sentence labelling and against asking the same hard cases again without it, judged by a held-back reader or checked labels. Paragraphs wrongly announced as holding a label are included, to count forced finds.
- **Overturn:** the loop-manager (D-031).

## D-138 — MiniMax and Kimi may judge beside DeepSeek, on public text; a small blind panel is read beside MV-127 and decides nothing there (2026-12-19, operator ruling via loop-manager; the design by the planner, supervised round 260, D-031)

- **Operator's words:** "We can use minimax, kimi and deepseek verify/use as independent judges/labellers if that helps".
- **How it is read (loop-manager's reading, kept by the planner):** the operator did not mention private text, so this covers public open-licence text and synthetic sentences only. D-117's guards for I9, frozen prompts, a spending cap for each run and the `50.00` USD total (no run may bring it above `48.00`) stay, and now count all cloud judges together; `6.26` is spent. All three keys are in the gitignored `.env` (Kimi's since 2026-12-19); no text has been sent under this ruling. Whether private text may ever be sent is with the operator; until then the answer is no.
- **What speaks against expecting much (records, LLM-built):** DeepSeek repeated `0.8067` of its roles in OOD-02 against a bar of `0.88`, and that run was invalid; in OOD-05 the kappa between its two reads was `0.7354`. MiniMax agreed with its own second reading at kappa `0.45` in MV-16 (sentence moves of an older scheme, thinking off), after failing calls and timeouts (D-041, D-042, D-045). Kimi (`kimi-k2.6`) with thinking off accepts temperature `0.6` only, so it cannot be made deterministic; in the iknosreview project one rerun of it repeated `7` of `21`, it tended to mark too much and MiniMax too little, and no outside labeller passed calibration there (another task and scheme). So it is quite possible that no judge passes.
- **Decided (row MV-132):**
  1. **A row and a freeze of its own, after MV-127's freeze is merged.** It does not hold up A587, its audit or MV-127 Step 2, and it changes nothing in them.
  2. **It decides nothing about the wording.** MV-127's rule was fixed without a panel and stays the only rule. The panel is reported beside it and shown on the page. If the panel speaks against the chosen wording, the page says so and the operator sees it before the scheme is frozen.
  3. **A judge is used only if it passes all three checks, fixed in the freeze:** at least `15` of `16` trial calls end in a parsed reply (D-045's criterion); at least `85 %` right on MV-127's synthetic rule check; at least `0.88` of its roles repeated on a second read of the same public sentences (OOD-02's bar, not lowered, and the same for Kimi although its temperature is forced: an answer that changes from read to read is no judgment to lean on). Trial and repeat check use OOD-01's public sentences, which have been read before, so round 2's fresh ones stay unread. A judge that fails is reported with its figures and not used. With no judge the result is "no usable panel"; with one, only its agreement with each local reader is reported, never called a panel; two or three are a panel. One read counts for each judge: no majority over repeated reads of the same model is taken to lift it over the bar.
  4. **Blind:** separate calls without memory; no judge sees the local readers' answers, another judge's, the name of a wording, or that there are several.
  5. **Use one:** does a wording also raise agreement among readers that took no part? Agreement of the judges with each other and with each local reader, for every wording, paired on the same public sentences, with whole-document intervals.
  6. **Use two:** the public sentences on which Qwen and Gemma differ, mixed with as many on which they agree. "Two functions" (both named) and "unclear" are allowed answers. Without the second group a high share of "two functions" would say nothing about the disputed sentences. The rule that picks the sentences is frozen before the local answers exist.
  7. **Use three, later:** the held-back judge that MV-131 asks for, and MV-128 and MV-130, each in its own freeze and only with a judge that passed here.
- **Limits, to stand in every record:** a majority of models is not the truth, and they may share errors. DeepSeek labelled the public top-up (OOD-05), so it is not independent of a model trained on that. The panel says nothing about private text. No expert judgment is replaced.
- **Overturn:** the operator for who may judge and on what text; the loop-manager for the design (D-031).

## D-139 — An outside judge reads one sentence at a time, three times, and the majority is its label (2026-12-19, planner, after supervised round 260, on the loop-manager's probe and proposal; delegated, D-031; amends D-138 item 3, before any freeze)

- **The probe (loop-manager, 10:49Z; exploratory, not frozen, not audited, its output not kept):** `16` synthetic borderline sentences, `8` roles as a bare list, thinking off. Agreement of a judge with itself, same request / batch reshuffled / one sentence for each call: DeepSeek `0.875` / `0.758` / `0.917`; Kimi `0.912` / `0.721` / `0.917`; MiniMax `0.938` / `0.746` / `0.917`. So the neighbours in the batch moved the answers more than the sampling did. This was the first text sent under D-138, all of it synthetic.
- **What it changes:** D-138 gave sampling as the reason against voting. OOD-02's repeat used another shuffle seed than its first read (checked in its code), so its `0.8067` mixes both causes; that the batch explains the miss is an inference.
- **Decided:**
  1. **One target sentence for each call**, in the same whole section that the local readers see; thinking off; the model id pinned and `system_fingerprint` stored where it is given. No setting is claimed to make a judge deterministic: Kimi takes temperature `0.6` only, MiniMax documents a fixed `1`, and an accepted seed proves nothing.
  2. **Three reads, the majority is the label**, the split is stored as the judge's certainty; three different answers are "unclear". The same number for every judge.
  3. **The repeat check is made on the voted label:** two separate sets of three reads on the same sentences, at least `0.88` equal. "Unclear" never counts as equal, so that a judge cannot pass by being unclear. The bar is OOD-02's and stays; it is fixed here after the probe and before any answer on real text. The single-read figure is reported beside it. This replaces the last sentence of D-138 item 3.
  4. **The rule check and the repeat check use wording C**, because most of MV-127's rule-check sentences follow rules that only C states. The judge is not told that there are others.
  5. **Use one compares two wordings, the present one and the one MV-127's rule has chosen**, after that choice. This costs a third less, and the panel decides nothing in any case. If the present wording is chosen, use one falls away.
- **Cost, the real limit (planner, measured on MV-127's frozen round 1):** such a prompt has about `28,000` bytes, some `7,000` tokens at four bytes each (an assumption). All `2,400` public sentences in three wordings and three reads would be about `150` million input tokens for each judge, near `144` USD for Kimi alone. So a sample is read: admission first, and only admitted judges go on. The row stays at `10.00` USD. If fewer than `200` sentences fit for use one at the prices of the day, without counting on cache discounts, the lane says what they would cost and the planner decides before the audit.
- **Added, local and free:** do Qwen's and Gemma's own labels move when the chunk limits move? MV-127's repeat sends the same chunks again and cannot show it. After MV-127's round 1 requests have ended, a seeded tenth of its chunks is read again with the limits shifted by five sentences, in the present wording. Reported; it changes nothing in MV-127.
- **Limit:** repeating measures steadiness, not correctness.
- **Overturn:** the loop-manager (D-031).

## D-140 — An invalid reading of the definition round ends too: a fixed fallback, one repair, then M, stated as not measured (2026-12-19, planner, supervised round 261, on the D-034 audit of PR #1665; delegated, D-031; completes D-133 item 5, before any reading)

- **The gap (audit, `issuecomment-7866577681`, finding B1):** for an invalid run the freeze said "repair it, read the same sentences again". The frozen commands cannot do that: answered requests are skipped, and a request that does not parse fails again at temperature `0`. The rule then asks for a repeat without end, while D-133 item 5 wants an end in every case, and the score shows its figures, so a repair chosen later would be chosen after seeing them. A sentence counts only if six answers parse. From the failure rates of older wordings the auditor simulates a `6` to `27 %` chance of falling below the `95 %` bar; the real rates of the new wordings are unknown.
- **Decided, the same for every wording, mark and reader:**
  1. **Fallback inside the reading.** A request that has not parsed after its three attempts is asked again in two halves, and a half that fails sentence by sentence, with the same section and wording. What still fails is unanswered. The number of requests split is reported for each wording and reader, and the agreement without them is given beside, deciding nothing, because the neighbours in a request can move an answer (D-139).
  2. **Too few answers after that: no second reading.** It would fail in the same way.
  3. **A reader that repeats less than `90 %` of its roles** reads all of that round's role requests once more, both passes and all wordings, into new files. Only the new reading counts, the old one is kept. Once for each reader and round.
  4. **Still invalid: the round ends.** After round 1, M is frozen, both marks keep their present wording, `epistemic_certainty` becomes the word list, no label is merged and there is no round 2. After round 2, the best of round 1 stays. M is D-133's default and holds only what the ruling asks for in any case.
  5. **Such an end is called "not measured".** The record and the page say that this round gives no agreement figure for the wording, and show the earlier figures as those of another wording. The operator sees it before the scheme is frozen (D-132 item 3).
  6. **The score of an invalid run shows and stores only the answered and the repeated shares,** under a name of its own, and nothing about agreement.
  7. **C must also get at least `85 %` of the nine 1(c) cases right, taken alone** (`8` of `9`, as M must), beside its bar on all `84`. Without this it could pass while failing all nine (finding A2). It holds for C2 too.
- **How it reaches the freeze:** Planner Amendment 2 to lane A587, then an audit of the difference, then the merge. No sentence has been read by a reader.
- **Overturn:** the loop-manager (D-031); the operator for D-132.

## D-141 — Two ends of the definition round that its code leaves to a rule: too few certainty answers, and a round 2 that is not approved (2026-12-19, planner, supervised round 1 after round 261, on the D-034 audit of PR #1665, `issuecomment-7867225295`; delegated, D-031; completes D-140, before any reading)

- **The gaps:** (a) the frozen score has no bar for unanswered certainty cues. In the audit's test `207` of `343` were missing and it still said `trained_mark`. (b) If round 1 asks for round 2 and the new text of the named pair never passes its audit, the commands wait without a frozen wording.
- **Decided:**
  1. **Certainty.** If `certainty.sentences` in `results-round-1.json` is below `326` of `343` (`95 %`), `epistemic_certainty` becomes the word list, called "not measured", and no kappa is given for it, whatever the stored file says. "Unsure" counts as unanswered. The rule can only move the outcome to the default.
  2. **Stability of the certainty answers** is not measured: the cues are read once and a repair does not read them again. The record and the page say so.
  3. **Round 2 not approved.** The amendment gets one repair after its audit. If it is not approved then, round 2 is not read and the round ends as D-140 item 4 ends an invalid round 2: the best of round 1 stays, round 2 is called "not measured".
  4. **No reading of round 2 before the amendment's audit is posted.** The code does not check this; the planner does, when it assigns the lane.
- **Why not in the code:** each is one number or one fact against a fixed rule, set before any reading. A fourth freeze would delay the round for unlikely cases.
- **Overturn:** the loop-manager (D-031); the operator for D-132.

## D-142 — The definition round's readers are claimed on a named card; only the claim changes (2026-12-19, planner, supervised round 1 after round 261, on the blocked result of lane A591; delegated, D-031; before any reading)

- **The fault:** the frozen commands of MV-127 claim `llm=gemma-26b` and `llm=qwen3.8-27b-hq` and pass `$GQ_MODEL`. Under the queue's present setting (`placement = "llamaswap"`) that is the plain name, while the frozen `check_model` accepts only an id on `c0` or `c2`. Both `read` commands refused before any request (leases `39e15df8cd`, `a74922bb3f`); there is no run folder and no reader was asked. The dry runs used fake readers and could not show it.
- **Decided:**
  1. In every `read` and `repair` command of both rounds the claim is `llm=c0.qwen3.8-27b-hq` for Qwen and `llm=c2.gemma-26b` for Gemma. Nothing else in a command changes; code, wording, sample, seeds and bars stay as frozen.
  2. A reader stays on its card for the whole of MV-127, repairs and round 2 included, so that no reading differs from another by its card.
  3. This is the case the queue's guide allows for naming a card: the work must stay on it. Both cards are used because Qwen's reading is the long one and c0 is free now.
  4. MV-128 and MV-132 (local part) write their claims in the same form; their audits check a real `$GQ_MODEL` against the check in the code, without a request to a reader.
- **Not chosen:** letting `check_model` accept the plain name. It reopens the freeze, and what Gemma's reply names for a plain request is not known.
- **Overturn:** the loop-manager (D-031).

## D-143 — A repeat share counts only if enough of the second reading was answered (2026-12-19, planner, supervised round 1 after round 261, on the D-034 audit of PR #1668, `issuecomment-7867787575`; delegated, D-031; before any agreement figure of MV-127 or MV-128 was computed)

- **The gap:** a reader must give the same answer at least `90 %` of the time on the tenth of the requests that is read twice, but no rule says how many of those sentences must have an answer. In the audit's test `2` of `249` were answered and the share was `1.0`. MV-127 has the same gap.
- **Decided:**
  1. **MV-128:** for each reader and mark at least `95 %` of the repeated sentences must be answered in both readings, else the run is invalid and the mark is not shown. In the code, with Planner Amendment 1 to lane A592.
  2. **MV-127:** its freeze is not touched while it is read. The planner counts for each reader, in each scored round, the repeated sentences with a role in both readings. Below `95 %` the round ends as D-140 item 4 ends an invalid one, called "not measured", whatever the stored file says. The audit of Step 2 checks the count.
  3. Both rules can only move an outcome to its default.
- **Blind:** MV-127's first reader was at about `200` of its requests; nothing was scored, and neither the planner nor the auditor has opened an answer.
- **Overturn:** the loop-manager (D-031).

## D-144 — The outside judges are DeepSeek and MiniMax-M3; Kimi is not asked in MV-132 (2026-12-19, planner, supervised round 2 after round 261, on the cost figures of PR #1670; delegated, D-031; amends D-138 and D-139 for this row, before any request and before the audit)

- **The question (D-139, cost):** if fewer than `200` sentences fit for use one, the lane reports the price and the planner decides before the audit. Lane A593 reports: at list prices without cache discounts, admission of all three judges takes `6.11` of the row's `10.00` USD, and `45` sentences are then left for use one with three judges, `117` with DeepSeek and MiniMax. The smallest number that gives any figure is `40`.
- **Decided:**
  1. **Kimi (`kimi-k2.6`) is not asked.** It takes `3.74` of the `6.11` USD, and its provider plans to retire it at the end of December 2026 (its pages, read on 2026-12-19), so it could not serve MV-128, MV-130 or MV-131 later, which is the use a judge is admitted for.
  2. **DeepSeek (`deepseek-flash`) and MiniMax-M3 stay.** By the same estimate the whole row then fits with all `200` sentences: `2.36` for admission, `5.32` for use one and `1.11` for use two, `8.79` USD together.
  3. **The rest of the freeze stands:** the `10.00` USD, the seeded order until `200` sentences or until the money ends, the prompts, samples, seeds and bars. Two admitted judges are a panel of two (D-138 item 3).
  4. `deepseek-flash` instead of OOD-05's `deepseek-v4-pro` is accepted: with the other model admission alone costs `5.18` USD. The repeat figures in D-138 belong to the other model and say little about this one.
- **Not chosen:** the lane recommends keeping the frozen rule with three judges. A difference between two wordings on `45` sentences would say almost nothing. Raising the row's cap spends more money on a model that is about to go.
- **What is lost:** a third, independent view; with two judges there is one judge pair. DeepSeek still labelled the public top-up, so only MiniMax is independent of a model trained on that.
- **How it reaches the freeze:** Planner Amendment 1 to lane A593, then one D-034 audit of the whole. It holds nothing up: use one waits for MV-127's rule.
- **Overturn:** the operator for who may judge (D-138); the loop-manager for the design (D-031).

## D-145 — Before any outside judge is asked: the private-text guard covers both rounds, and an agreement needs answers behind it (2026-12-19, planner, supervised round 2 after round 261, on the D-034 audit of PR #1670, `issuecomment-7868665534`; delegated, D-031; before any request)

- **The gaps (audit, verdict `ready-with-nits`):** (M1) the last guard compares an instruction with the private rows of round 1 only. In the auditor's test an amended wording (C2) that held a private sentence of round 2 reached the fake provider. (M2) The floor of use one counts the sentences read, not those answered: `3` of `13` answered gave a kappa of `1.0` as measured. Once Step 2a has run, the freeze can no longer be taken again.
- **Decided: both are repaired in code now,** and not by a rule beside the code. I9 does not rest on someone remembering a check. It costs nothing that matters: use one waits for MV-127's rule.
  1. **M1:** an instruction is refused if it shares six words in a row with a private row of round 1 **or** round 2 of MV-127. If one of the two files is missing or its hash is not the frozen one, nothing is sent.
  2. **M2:** a figure of agreement is given only if every rater in it has a role for at least `95 %` of the sentences read, "unclear" counting as none, beside the floor of `40` common sentences. Otherwise it is "not measured", with the counts and without the figure. This is D-143's share, taken for each rater.
  3. **Minor 1, 2, 3, 6 and 8 of the audit** go with it: a cut last line of `stops.jsonl`; a judge that stopped no longer counts in the end; a result file also when both judges are lost; `--lost` only for a judge whose last run ended in a stop; a local reader that stays on its card, and an unload that works when the reading failed before its first line.
- **Left to rules for Step 2a (minor 4, 5, 7):** no repeated runs against http 5xx; a trial that failed in an outage is reported as an outage, and the planner decides; `score-admission` never runs beside `admission`; a judge that fails for money is reported as that. Above about `0.377` tokens a byte both would.
- **How it reaches the freeze:** Planner Amendment 2 to lane A593, then an audit of the difference. No judge has been asked.
- **Overturn:** the loop-manager (D-031); I9 stands above it.

## D-146 — Cost no longer decides the judge tests: three judges, all 200 sentences, and use one at once (2026-12-19, operator ruling via loop-manager, 14:30Z; the design by the planner, supervised round 2 after round 261, D-031; before any request)

- **Operator's words:** "DO not worry about the budget. just execute the judge tests". **The loop-manager's reading, kept by the planner:** for MV-132 the row's `10` USD cap does not hold, nor the `50` USD total where it would stop this row. It is about money and speed, not about the private-text guard or the audit.
- **Replaces** D-144 items 1, 2 and 4, D-139 item 5 and the cost limit of D-138 and D-139, for this row only. Other paid rows keep D-117's total; this row's spending is logged and counted apart.
- **Decided:**
  1. **Three judges again:** DeepSeek, MiniMax-M3 and Kimi (`kimi-k2.6`, the operator supplied its key). If one fails admission or goes away, the others go on. Kimi's retirement at the end of December matters for later rows only.
  2. **DeepSeek is `deepseek-v4-pro`,** chosen once, before any answer is read. Price was the only reason for `deepseek-flash`. It is the larger model and the one that D-138's figures belong to (`0.8067`, `0.7354`, under another way of asking); no record here compares the two. It also labelled the public top-up (OOD-05), which is stated and does not touch the comparison of wordings. If its documentation does not allow thinking off with a set temperature, `deepseek-flash` stays.
  3. **All `200` sentences for every admitted judge,** none cut for money. A slow judge does not hold up the others.
  4. **A technical stop only,** against a loop or a retry storm: `3` times the module's own estimate for each judge and phase, and `150` USD for the row. The planner expects about `49` USD at `0.25` tokens a byte, and about `68` at `0.35`. The real spending is logged for every request.
  5. **Use one starts as soon as admission is closed.** It waited for MV-127 only to save a third of its cost. It reads the three wordings P, M and C on the same sentences. **Nobody reads its answers before MV-127's wording is final,** round 2 included: the code gives no figure and prints no label until then, and no one who writes or audits a wording opens them. An amended wording (C2) would be read afterwards on the same sentences.
  6. **Use two starts when MV-127's round 1 has its final score,** because it needs the two local readers' answers: on the wording that is then frozen or, if round 2 is asked for, on the best of round 1. Its answers stay unread in the same way.
  7. **D-145 stands and goes further:** an instruction is also compared, by the code, with every section of the three private documents, not only with the sampled rows.
- **Unchanged:** public and synthetic text only; the three admission bars; the panel informs and decides nothing about the wording; one independent audit before any request.
- **How it reaches the freeze:** Planner Amendment 3 to lane A593. Its second amendment (D-145) was delivered at `395da7d7` before this ruling arrived; the audit that had begun was stopped, and one audit now covers both.
- **Overturn:** the operator; the loop-manager for the design (D-031).

## D-147 — Claude Sonnet as a fourth outside judge, Haiku only through admission, under a key of its own with 100 USD in all (2026-12-19, operator ruling via loop-manager; the design by the planner, supervised round 2 after round 261, D-031; before any request)

- **Operator's words:** "You are also authorized to use claude api. 100 usd budget, but use sonnet/haiku only".
- **Limits (ruled, or the loop-manager's reading kept by the planner):**
  1. `100` USD **in all for this key**, every later row included, enforced in code before each request and logged apart from MV-132's spending: one ledger file for the key, not one for each row.
  2. Only the ids `claude-sonnet-5-5` and `claude-haiku-5-5`. Any other id is refused in code, at the one place that sends.
  3. Public and synthetic text only, under the private-text guard of D-145 and D-146. Private text to outside judges is not allowed.
  4. The key stands in the main checkout's gitignored `.env` as `CLAUDE_JUDGE_API_KEY`. The judge's code reads it from that file by that name. It is never printed, never put into an environment variable, and never called `ANTHROPIC_API_KEY`: a Claude Code lane that finds that name could be billed to it.
- **Decided (row MV-133, a freeze of its own):**
  1. **Nothing of MV-132 waits or changes.** The new module imports its code and edits none of it.
  2. **Sonnet:** the same three admission checks and bars, the same finished prompts, one sentence a call, three reads, the majority as its label; then use one (P, M and C) and use two on the same sentences and pairs as MV-132.
  3. **Haiku:** admission only. It says whether Haiku can serve for volume in later rows; it reads neither use.
  4. **Sealed like MV-132 (D-146 items 5 and 6):** no label, count or agreement is shown or stored outside the journals before MV-127's wording is final.
  5. **Reported beside MV-132's panel,** never counted into its end: Sonnet with each judge and each local reader. It decides nothing about the wording.
- **What stands in every record:** Claude Opus wrote the wording advice (D-133) and Claude lanes wrote the candidate wordings, so **a Claude judge is not independent on which wording is better**. It is worth more on the sentences on which Qwen and Gemma differ (use two), and later for MV-130 and MV-131, each with a freeze of its own.
- **Overturn:** the operator for the limits; the loop-manager for the design (D-031).

## D-148 — The definition round goes on to its second and last round: what the one amendment may do (2026-12-19, planner, supervised round 2 after round 261, with the loop-manager's input; delegated, D-031; under D-132, D-133 and D-140, after round 1 was scored and before any sentence of round 2 is read)

- **Round 1 (PR #1672; D-023 audit `issuecomment-7870652618`, `3,161` values recomputed, `0` differ):** agreement of the two local readers is `0.621` for P, `0.633` for M and `0.659` for C. M passes every bar. C misses one: Gemma gets `7` of the nine 1(c) cases right and needs `8`. The frozen rule asks for round 2; M is the wording that stays if C2 does not take over.
- **Counts the planner has to state:** D-143 item 2: `249` of `249` repeated sentences have a role in both readings, for each reader (bar `95 %`), so round 1 is measured. D-141 item 1: `338` of `343` certainty cues (bar `326`), measured; `epistemic_certainty` becomes the word list. Both marks of D-134 keep their present wording.
- **Decided:**
  1. **The bar stays.** No exception for C after its figures were seen.
  2. **Round 2 is read.** It costs about `2` hours of the two readers and no money. Ending in M now would give up a wording that may be better, for a miss of one case.
  3. **The amendment stays inside the freeze.** It may change only limitation and finding: definition, question, examples, near misses, and the rule of one against the other. The right label of both missed cases is finding, so the two rules (what the work proves is a finding; "indicates that" alone is no causal link) may be made clearer in finding's own text. Finding's rules against background and against explanation stay closed.
  4. **The named pair is a tie.** Under C, limitation is confused with finding `30` times and with background also `30` times. The code took finding because it stands first in the list of roles. No rule for a tie was written down; the frozen code's choice stands and is said openly.
  5. **The cases are known.** C2 is written by someone who knows the nine cases and the two misses. No check sentence, paraphrase or look-alike goes into the wording, and every record says that C2's share on the nine cases is weaker evidence than C's was.
  6. **If C2 misses, M is frozen** with weak labels shown as weak. There is no third round (D-132).
- **A warning no guard sees:** `83` of the `852` sentences on which the readers disagreed under P became agreed background under C (`34` under M). In `60` of them Gemma already said background and Qwen followed; Qwen had said method `26` times and finding `13` times. Counted as still disagreeing, a worst case after the fact, C's gain over P falls from `+0.037` to `+0.000` (`-0.024` to `+0.025`). Against a pure fallback: on the sentences where nobody says background, kappa also rises, from `0.707` to `0.731`. The record and the operator's page (MV-124) say this in plain words, and the same count is given for C2.
- **Order:** the amendment (lane A597), its own D-034 audit, at most one repair (D-141 item 3), the merge, then the readers. The outside judges' answers stay sealed until the wording is final (D-146 item 5).
- **Overturn:** the loop-manager (D-031); the operator for D-132.

## D-149 — Two outside judges failed their trial on technical grounds: one repair and a second trial for these two (2026-12-19, planner, supervised round 2 after round 261, on the loop-manager's finding; delegated, D-031; under D-146, whose operator's words are "just execute the judge tests")

- **What happened (admission of MV-132, 16:58Z):** MiniMax-M3 is admitted (rule check `79` of `84`, nine cases `9` of `9`, repeat `0.883`, bar `0.88`). DeepSeek and Kimi failed the trial of `16` calls and were asked nothing more, so **no label quality is known for either**.
  - **Kimi, `0` of `16`:** all replies finished normally with about `10` tokens. The frozen check takes any nonzero count of reasoning tokens as thinking. Three synthetic sentences that the loop-manager sent by hand, outside the ledger, gave the plain label, an empty reasoning text and a count of `1`.
  - **DeepSeek, `14` of `16`:** two replies were cut at `128` tokens; `15` were needed. What stood in the two replies is not known.
- **Decided:**
  1. **They are repaired, not dropped.** Thinking now means: a non-empty reasoning text, a thinking tag in the reply, or more than `4` reasoning tokens. An empty block is counted with a token or so; four tokens hold no reasoning. The reply limit for the two is `1024`. **The parser stays:** a reply that explains itself and gives no plain label still fails.
  2. **A fresh trial and admission for these two only,** with the same sentences, prompts and bars. The old rows are kept and reported beside. One repair: what fails now is out for this row.
  3. **MiniMax is untouched.** It stays at `128` (`0` of its `628` replies were cut) and starts use one at once. The record says which judge had which limit.
  4. **The old freeze is not opened again.** It refuses a new freeze once requests exist, and rightly. The change is a small module of its own with its own record, lock, ledger and folder (lane A600), so MiniMax's reading does not hold up the two others.
  5. **A short independent audit of the difference** before any request.
- **Said openly in every record:** the change was made after the trial had failed. The guard, the sealing (D-146 items 5 and 6), the money stop of `150` USD for the row and "decides nothing" are unchanged.
- **For MV-133:** the same two points go into its freeze by Planner Amendment 1 to lane A596, before its audit.
- **Overturn:** the loop-manager (D-031).

## D-150 — Claude as an outside judge: the rules that bind its run (MV-133 Step 2) (2026-12-19, planner, supervised round 2 after round 261; delegated, D-031; under D-147 and the D-034 audit of PR #1678)

The audit found the freeze ready, with two weak points that a rule closes and no code (`issuecomment-7873286662`). Stated before the first request (`issuecomment-7873286955`):

1. **A trial lost only to http 4xx, with no reply received, is repaired once:** the cause is found, that model's journal is renamed and kept, the same command is run again. It is not the model's failure.
2. **Nobody runs `score-uses` of MV-132 or MV-133 while MV-127's round 2 is open,** and the rulings `round-1-not-measured` and `round-2-not-approved` are given to no command of either row: both are false since D-148, and with one of them a score would open sealed answers (D-146 item 5). `--close` and `--without-mv132` only on the planner's written word.
3. **A run is ended with SIGTERM only,** and the process must be gone before the same command is started again.
4. **Checkpoint before Sonnet's use one:** measured tokens a byte, cache reads and the projected cost. Up to `75` USD the run goes on by itself; above that the planner decides.
5. **The operator's limit of `100` USD is real money, and the ledger could be up to `10 %` low** if the account were set to a region in the United States. So no use begins if the ledger plus its projected cost would pass `88` USD. The stop in code stays at `100`.

**Also noted:** DeepSeek failed the second trial (`13` of `16`, two replies cut at `1,024` tokens) and is out for MV-132 by D-149's own rule; Kimi is admitted. The panel is MiniMax and Kimi.

**Overturn:** the loop-manager (D-031); the limit in item 5 is the operator's.

## D-151 — Background and compare-or-contrast are accepted into the scheme as they stand in wording M (2026-12-19, operator ruling via loop-manager; under D-132 and D-133)

- **Operator's words:** on the report that background stood at `0.56` and compare or contrast at `0.59`, both below the `0.60` bar: "Still above 50. I think we should fold in." Asked which were meant: "I mean 0.56 and 0.59 are above 0.50, should fold in".
- **The loop-manager's reading, kept by the planner:**
  1. `provide_background_or_context` and `compare_or_contrast` go into the frozen scheme as full roles, as M words them. They are not dropped, not merged into other roles and not reworded again.
  2. Their being under `0.60` does not hold up the freeze of the scheme, the short page (MV-124) or the work after it.
- **The condition for applying it is met.** The ruling was given on unaudited figures and holds only if both values stay above `0.50`. The D-023 audit of round 2 (`issuecomment-7873871934`, `0` values differ) confirms `0.557` (`0.501` to `0.610`) for background and `0.586` (`0.521` to `0.652`) for compare or contrast.
- **What it does not say:** it names these two roles only. It sets no general bar of `0.50`, changes no frozen rule or result of MV-127, and does not decide `states_own_conclusion`, which stays a candidate for the page. Both measured values are still reported, with "weak" beside them as the frozen rule names it. MV-130 and MV-131 keep their order.
- **What follows (planner, D-031):** the page shows both roles with their definition, their value and "weak", says that the operator has accepted them, and does not ask about them again. It asks `16` questions instead of `18`. This reaches lane R313/A605 as Planner Amendment 1 after its first result and before its audit.
- **Overturn:** the operator.

## D-152 — The definition round has ended: the role wording is M, and the operator's page is built with it (2026-12-19, planner, supervised round 2 after round 261; delegated, D-031; under D-132, D-133 and D-148)

- **Result (PR #1681, merge `e1b145b5`; D-023 audit `ready-with-nits` `issuecomment-7873871934`, `2,872` values recomputed, `0` differ):** C2 does not take over. It misses all three conditions: the overall bars (lower end against P `-0.027`, bar `-0.02`; Gemma's spread of roles `0.886`, bar `0.90`), not worse than M (`-0.032`, bar `-0.02`), and a higher agreement on limitation than M (`0.604` against `0.646`). On public text alone the rule gives M too.
- **D-143's count:** repeated sentences with a role in both readings: Gemma `284` of `284`, Qwen `282` of `284` (bar `95 %`). Round 2 is measured.
- **Decided:**
  1. **M is the wording of the eight roles.** There is no third round. The seven trained marks keep their present wording (round 1), and `epistemic_certainty` is found by the fixed word list.
  2. **Why M, said openly:** it removes two contradictions, adds the rules of D-117 section 1(c) and passes every bar. **It was not shown to agree better than the present wording:** `+0.012` in round 1 and `+0.002` in round 2, and both intervals include `0`. Agreement is about `0.63` in all wordings.
  3. **Shown as weak:** `compare_or_contrast` (`0.586`) and `provide_background_or_context` (`0.557`). Limitation was weak in round 1 (`0.581`) and passes in round 2 (`0.646`); that change is not shown to be real. No label is merged. The operator has accepted the first two as full roles (D-151).
  4. **The scheme is not frozen yet.** It is frozen by decision after the operator's look (D-132 item 3). D-132's holds stay until then.
  5. **The page (lane R313/A605, MV-124)** takes its text and examples from MV-127's round 1 papers, because both readers have labelled them under M. Only `hedged` and `quantified` are read there anew, locally, in their unchanged wording. The candidate `states_own_conclusion` stands on it as a question (D-135 item 6).
  6. **The sealed judges are opened:** the one score of MV-132 runs now (lane R313/A606), without a ruling. Nobody reads C2 with an outside judge. MV-133's score waits for its own two uses and for MV-132's result.
- **Beside (PR #1680, merge `8bae85e1`):** moving the limits of a request by a few sentences changes `13 %` of Gemma's labels and `8 %` of Qwen's; reading the same request again changes `1 %` and `0 %`. So part of what looks like disagreement of two readers comes from how the text was cut.
- **What it does not show:** two models can agree and both be wrong. No person has judged a label.
- **Overturn:** the loop-manager (D-031); the operator for the scheme.

## D-153 — The scheme page says where its examples fit badly and is offered for a computer only; Sonnet is the first outside judge to try in MV-131 (2026-12-19, planner, supervised round 3 after round 261, on the D-023 audits of PR #1684, `issuecomment-7876133588`, and PR #1685, `issuecomment-7876013871`; delegated, D-031; under D-130, D-151 and D-152)

- **The page (MV-124, Planner Amendment 2 to lane R313/A605):**
  1. Words only. The rule, the sections and the examples stay as frozen; no example is swapped by hand, also where an example fits badly. The page says instead that some examples fit badly and that the definition is what is judged.
  2. The standing caveat "no person has confirmed any label" becomes "no person has checked a label on a sentence" on this page. Since D-151 the old words contradict "2 already accepted".
  3. At `390` px three questions lose the first tap, and a second tap can save another answer. The cause is in the operator's shared review template, outside this repository. It is neither changed nor patched here; the operator is asked (dashboard, open). **Until it is mended the page is offered for a computer only.**
  4. A browser look counts answers only if they were given with real input events; a click made by a script inside the page does not show that a person's click is saved.
- **The outside judges (MV-133):** Sonnet is the first one to try in MV-131, for comparing two ways of asking over many sentences, after a repeat check on that task. Windows of two to four sentences have not been measured. No outside judge decides a single sentence, and none is supported yet for MV-130. Haiku is not asked again: its failure does not hang on the two cut reads.
- **Overturn:** the loop-manager (D-031); the operator for the page and the template.

## D-154 — A slow result about a sentence is stored under that sentence's own text (2026-12-20, planner, supervised round 5; delegated, D-031; under D-050; on the measurement of LY-10's item 4, PR #1688)

- **Found (R313/A610, lease `794bd55c2c`, invented signals):** the store keeps a confirmed result over a provisional one only for the same content hash. The fast layer stores a sentence under the hash of the sentence, a section review stores it under the hash of the whole section. So after a section review an unchanged sentence that is offered again loses its confirmed result.
- **Decided (row LY-11):**
  1. A result is stored under the hash of the text of the unit it speaks about. What the review read, the whole section and its context, decides whether the review is stale and what the cache holds; it does not name the result.
  2. Whoever submits a section review gives the hashes of its sentences along. A result about a sentence that was not named stays under the hash of the reviewed text, as before.
  3. After an edit elsewhere in the section, an unchanged sentence keeps its last confirmed result until the next review. That was so already (LY-09, "Not in it"); whether the editor marks such a result as older stays with the row that wires it.
- **Not chosen:** storing the fast layer's result under the hash of the section. Every edit would then drop the confirmed result of every sentence in the section, which is the flicker that architecture section 5.5 ("a stable picture") avoids.
- **Cost:** O(sentences of one section) for each submission. No flag, gate, threshold or stored file changes.
- **Overturn:** the loop-manager (D-031).

## D-155 — While the scheme waits for the operator, the analysis lane checks the two support checkers against human labels on public data (BM-02) (2026-12-20, planner, supervised round 6; delegated, D-031; on the precedent of D-067; under D-050, D-056, D-110 and D-132)

- **Found:** rounds 3 to 5 said that no analysis lane could be planned. A reading of the open rows found one that reads no role and no mark: BM-02. The two checkers behind MV-115, MV-117, MV-121 and MV-125 (`FactCG-DeBERTa-v3-Large` and `DeBERTa-v3-large-mnli-fever-anli-ling-wanli`) have never been measured here against a human label. MV-125's audit says that FactCG is at chance on our pairs alone (`Recall@5` `0.1210` against `0.1133`), and that this does not show that it fails against expert labels. Our reference for "supports" was itself built by models, so the fault may be in the checker or in the reference.
- **Why D-132 does not hold it (the planner's reading):** it holds "new downstream work that depends on the scheme" and names "rescues for G-05 to G-08". BM-02 reads no role, no mark and no text of ours, trains nothing, labels nothing and changes no flag, threshold or gate. It is a component check, as BM-04 was under D-067. Nothing in it is offered as a step towards G-07 or G-08.
- **Decided:**
  1. BM-02 runs now, on SciFact instead of SummaC or AggreFact: scientific claims with evidence sentences marked by annotators, closer to reports than news summaries, openly downloadable, with a licence that allows it (claims CC BY 4.0, abstracts ODC-By 1.0). AggreFact is gated and does not allow derived versions.
  2. The question, data, bars and consequences are frozen in the row before any score is made (D-034). Step 1 is blind; step 2 needs its independent review and merge first.
  3. Network and I9 as in D-067 item 2: one GET for a public file, nothing is sent; all scoring is local.
- **Not taken:** RD-02's uncertain band. D-132 holds its neighbour OOD-07 by name although that row reads no role label, so the band waits for the scheme or for the loop-manager's word.
- **Overturn:** the operator any item; the loop-manager the planner's reading and choices (D-031).

## D-156 — The next analysis lane measures the open embedding candidates of G-03 on sentence roles that people labelled (BM-06) (2026-12-20, planner, supervised round 7; delegated, D-031; on the precedent of D-067 and D-155; under D-050, D-056, D-102, D-110 and D-132)

- **Found:** G-03 stands first in phase 1, and the gate brief lists its candidates Jina v3, Nomic Embed and a Qwen3-Embedding size as not measured. MV-92 compared only models that were already on this machine, on roles that models labelled. The scheme still waits for the operator's 16 answers, and BM-02 step 2 is a run of minutes, so without a new row no analysis lane would follow it.
- **Why D-132 does not hold it (the planner's reading):** BM-06 reads no role or mark of our scheme and no text of ours; the labels are crowd annotators' on public abstracts. It changes no default, flag or gate, and it is not a formal run of G-03, which waits for the operator's word in the gate brief.
- **Decided:**
  1. BM-06 runs on CSAbstruct with Qwen3-Embedding-0.6B and modernbert-embed-base against BGE-M3. The second is both the Nomic and the ModernBERT candidate. Jina v3 is left out: its licence forbids commercial use and it needs remote code.
  2. Data, tasks, bars and consequences are frozen in the row before any candidate is downloaded (D-034). Step 1 is blind; step 2 needs its independent review and merge first.
  3. Network and I9 as in D-067 item 2: plain downloads of public model files at a pinned revision, nothing of ours is sent; all encoding is local.
- **Not taken:** BM-03 (style embeddings). Register belongs to the later category layer (G-12, G-06), so it would help nothing now.
- **Overturn:** the operator any item; the loop-manager the planner's reading and choices (D-031).

## D-157 — The next frozen analysis run asks whether context helps BGE-M3 on sentence roles that people labelled (BM-07) (2026-12-20, planner, supervised round 9; delegated, D-031; on the precedent of D-067, D-155 and D-156; under D-050, D-056, D-102, D-110 and D-132)

- **Found:** G-03.2 names three ways to embed a sentence: alone, by late chunking and with a contextual prefix. The gate brief lists the prefix as not measured. Late chunking was measured once, by MV-92, on roles that models labelled: macro-F1 fell by `0.2694`. That arm changed two things at once: it gave the sentence its context, and it took the mean over the tokens, while the baseline takes the first token, for which BGE-M3 was trained. So the record cannot say which of the two did the harm.
- **Why D-132 does not hold it (the planner's reading):** as for BM-06. BM-07 reads no role or mark of our scheme and no text of ours, trains nothing that ships and changes no default, flag or gate. It is not a formal run of G-03.
- **Decided:**
  1. BM-07 runs on BM-06's data, tasks and bars, with one encoder (BGE-M3) and four ways to use it: alone, with the sentence before it as a prefix, late chunking, and alone with the mean over its tokens, which is the control for late chunking.
  2. In an abstract, context gives away position, and position alone carries much of the role (BM-04: kappa `0.493`). So task 1 adds position and length to every arm, and context counts only for what it adds beyond them.
  3. The row is frozen before any figure of BM-06 exists (D-034). Step 1 is blind; step 2 needs its independent review and merge first. Nothing is downloaded.
- **Not taken:** whitening (MV-92 found it mixed; a third question in one row), and a second encoder.
- **Overturn:** the operator any item; the loop-manager the planner's reading and choices (D-031).

## D-158 — The next frozen analysis run asks whether whitening helps and whether fewer dimensions suffice on sentence roles that people labelled (BM-08) (2026-12-20, planner, supervised round 10; delegated, D-031; on the precedent of D-067 and D-155 to D-157; under D-050, D-056, D-102, D-110 and D-132)

- **Found:** with BM-06 and BM-07 run, what G-03.2 and G-03.5 still lack on human labels is whitening and truncated dimensions. MV-92 called whitening mixed, but it compared whitened vectors that kept their document's mean with plain vectors that had it removed (`normalize_oof_zca_whitened` and `normalize_doc_centred` in `experiments/d112_g03_embedding_discovery.py`), so two things changed at once. Its `eps` of `1e-2` is also at least ten times the average variance of a direction (at most `1/1,024` for vectors of length 1), so it hardly whitened. Its figures for shortened vectors carry its own caveat: each fold had its own axes.
- **Why D-132 does not hold it (the planner's reading):** as for BM-06 and BM-07. BM-08 reads no role or mark of our scheme and no text of ours, trains nothing that ships and changes no default, flag or gate. It is not a formal run of G-03.
- **Decided:**
  1. BM-08 runs on the vectors that BM-07 stored, with both sides centred by abstract and every transform fitted on `train` alone. It needs no card and no new encoding.
  2. For fewer dimensions the question is whether they keep enough, so the bar is a largest allowed loss, `0.03`, the size that counts as a gain elsewhere.
  3. The row is frozen before any figure of a whitened or shortened vector exists on this data (D-034). The readings of BM-06 and BM-07 were known. Step 1 is blind; step 2 waits for its independent review and for BM-07's audit and merge.
- **D-102:** after BM-07 no frozen work of this project can use an RTX 3090 until the scheme is frozen. BM-08 stocks the CPU only.
- **Not taken:** the late-chunked vectors of BM-07 as a second input, and MV-92's `eps` as a second whitening; each would be a further question in one row.
- **Overturn:** the operator any item; the loop-manager the planner's reading and choices (D-031).

## D-159 — The operator keeps the scheme's labels as worded and adds `states_own_conclusion`; two marks are still open, so the scheme is not frozen (2026-12-20, operator ruling on page `scheme-public-r313-g`, via loop-manager; the plan by the planner, supervised round 11, D-031; under D-132, D-151 and D-152)

- **The operator's answers** (page file sha256 `fe2f2a23…676768911`, saved 2026-12-20T05:48:25Z, no notes written):
  1. **Keep**, as wording M has them, six roles: `report_finding_or_observation`, `state_limitation_or_caveat`, `explain_mechanism_or_cause`, `propose_or_recommend`, `describe_method_or_procedure`, `define_or_classify`. With the two accepted by D-151 all eight roles are decided.
  2. **Keep**, in their present wording, the seven trained marks: `signposting_or_metadiscourse`, `quantified`, `comparative_or_contrastive`, `hedged`, `cites_source`, `causal_or_explanatory`, `evaluative`.
  3. **Add** `states_own_conclusion`, in the wording of MV-128 (D-135 item 2).
- **Not answered:** `epistemic_certainty` (found by the fixed word list, D-152) and `scope_or_limitation` (dropped so far). The loop-manager is asking the operator. Nobody fills them in. **The scheme is frozen by a later decision, when both answers are passed on; until then every hold of D-132 stands.**
- **What this is:** one person's look at definitions with examples. No person has checked a label on a sentence. The agreement figures stay as reported, with "weak" beside the two roles of D-151. `test_half` (MV-123 Step 2) stays unauthorized and the formal gate runs stay on hold.
- **Answer added (operator in chat, passed on by the loop-manager, 2026-12-20, after the text above):** `epistemic_certainty`: **Keep**, as the fixed word list, as it is (D-152). So it stays in the scheme, is found by the list, and is no trained mark. **Still open:** `scope_or_limitation`; the operator asks whether there is a way to make it work, and the loop-manager is answering. Nobody fills it in, the scheme is **not frozen**, and every hold of D-132 stands.
- **The freeze text, ready but not in force:** "The scheme is frozen: the eight roles in wording M; the seven trained marks in their present wording; `states_own_conclusion` in MV-128's wording; `epistemic_certainty`: [the operator's answer]; `scope_or_limitation`: [the operator's answer]. A later change of any wording needs the operator."
- **Planned (planner), none of it run before the freeze:**
  1. **Relabel (new row MV-134):** both local readers read the eight roles in wording M and `states_own_conclusion` on the `6,037` discovery sentences and on OOD-01's public evaluation sentences. The seven kept marks are not read again, because their wording did not change. Neither open mark is part of it; if `scope_or_limitation` comes back, it gets its own small reading.
  2. **Whose yes counts:** the rule for the other labels, MV-84's. Where the two readers agree, that is the label. Where they differ, the training target is split `0.5`/`0.5`, and the sentence counts in no evaluation and no reported share. MV-128 found that Gemma says yes far more often than Qwen (`35 %` against `22 %`), so the share that is split is reported. *(Corrected the same day, before anything was built on it: the first text said that a difference gives no training label. MV-84 trained on `5,940` role targets, `4,102` agreed and `1,838` split; lane R313/A622 measured this and stopped.)*
  3. **No agreement bar can reopen a wording** (D-132: the round has ended). The bars are on the reading itself: answered and repeated.
  4. **Retrain (new row MV-135):** MV-84's recipe on the new labels, compared on the same folds, then a production checkpoint in place of MV-122's. OOD-05's top-up stays out: its gain was fragile and it harmed a mark (MV-126).
  5. **Then MV-130** (grounds of a claim; its unit is now `states_own_conclusion`), **then MV-131** (hard cases).
- **Allowed now:** the blind Step 1 of MV-134, which asks no reader and makes no label.
- **Overturn:** the operator items 1 to 3 of the answers; the loop-manager the plan.

## D-160 — The next frozen analysis run asks whether late chunking's gain on examples is more than position (BM-09) (2026-12-20, planner, supervised round 12; delegated, D-031; on the precedent of D-155 to D-158; under D-050, D-056, D-102, D-110 and D-132)

- **Found:** after BM-06 to BM-08 one arm of G-03.2 is undecided for BGE-M3: late chunking. It is no better for roles and better for examples (P@5 `+0.0349`), but `0.5224` of its neighbours stand in the same fifth of their abstract, against `0.3478` for the sentence alone, and BM-07 had no correction for position in that task. If the gain is position, a filter on the place does the same without a second way of encoding.
- **Why D-132 does not hold it (the planner's reading):** as for BM-06 to BM-08. BM-09 reads no role or mark of our scheme and no text of ours, trains nothing and changes no default, flag or gate. It is not a formal run of G-03.
- **Decided:**
  1. BM-09 runs on the vectors that BM-07 stored, with the pool of examples held to the same fifth of the abstract for every arm. It needs no card and no new encoding.
  2. BM-07's bars stay. Its whole gain was only just above the bar of `0.03`, so "not decided" is a likely end; the bar is not lowered for that.
  3. The row is frozen before any neighbour under this control is computed (D-034). BM-07's figures were known. Step 1 is blind; step 2 waits for its independent review and merge.
- **D-102:** this stocks the CPU only. No frozen work of this project can use an RTX 3090 until the scheme is frozen (D-159: two answers are open).
- **Not taken:** a correction by a fitted model of position, and the sentence alone with a bonus for place; each adds a choice that would have to be tuned.
- **Overturn:** the operator any item; the loop-manager the planner's reading and choices (D-031).

## D-161 — The label scheme is frozen: eight roles in wording M, seven trained marks, `states_own_conclusion`, and `epistemic_certainty` as a word list; `scope_or_limitation` stays out; the holds of D-132 are lifted (2026-12-20, operator ruling "As recommended", via loop-manager; recorded by the planner, supervised round 12; D-132 item 3, completes D-159)

- **The operator's last two answers:** `epistemic_certainty`: **Keep**, as the fixed word list, as it is. `scope_or_limitation`: **stays out**, as it was worded. With D-151 and D-159 all `16` questions of page `scheme-public-r313-g` and both weak roles are decided.
- **In force from this decision:** the scheme is frozen: the eight roles in wording M; the seven trained marks in their present wording (`signposting_or_metadiscourse`, `quantified`, `comparative_or_contrastive`, `hedged`, `cites_source`, `causal_or_explanatory`, `evaluative`); `states_own_conclusion` in MV-128's wording; `epistemic_certainty` found by the fixed word list of D-152 and not trained; no `scope_or_limitation`. A later change of any wording needs the operator.
- **The line the frozen code looks for** (MV-134, step 1):

```text
Scheme-Frozen: wording-M+states_own_conclusion
```

- **The one exception:** one test of one new candidate mark, D-162. Nothing else is worded, tested or added.
- **Holds of D-132, lifted:** relabelling and retraining (MV-134 step 2 once its step 1 is reviewed and merged, then MV-135); product wiring of the role and mark models; rescues for G-05 to G-08; OOD-07; RD-02's uncertain band (D-155); pages that show the scheme in its frozen wording.
- **Not lifted by this:** PR #1655 holds a freeze under the old wording and MV-122's bundle; it is rebuilt on MV-135's checkpoint before it is audited or merged (D-132 item 4). `test_half` (MV-123 Step 2) stays **unauthorized**, and the formal gate runs stay on hold; both are the operator's.
- **What this is and is not:** one person accepted definitions with examples. No person has checked a label on a sentence. The agreement figures stay as reported, with "weak" beside the two roles of D-151.
- **Overturn:** the operator.

## D-162 — One test of one new candidate mark, `states_a_limitation`, on new public text; added only if two readers agree and it says more than the role does (MV-136) (2026-12-20, authorized by the operator via loop-manager; the bar for "enough" and the design by the planner, supervised round 12, D-031; the only exception to D-161)

- **The operator's conditions:** new public text that was not used to write the wording; the two local readers; no cloud cost; wording, bars and reading rule frozen before any answer (D-034). It is added only if agreement reaches `0.60` **and** it finds enough limitations on sentences whose role is not `state_limitation_or_caveat`. How often each reader says yes is reported. It is finished before MV-135 retrains, so that we train once, and it does not delay MV-134. If it fails, the mark is dropped for good, with no second wording, and limits that span several sentences belong to MV-131.
- **Wording:** `flags_limitation` of D-114 (`experiments/d114_atomic_scheme.py`; kappa `0.5756`, in MV-73 `0.5968`), with the three hard exclusions of `docs/discovery/d117-carbon-rubric-advisory-r313.md` (Track 1 mark prompt, field 2) added word for word: criticism of outside prior work, problems already solved, neutral error, loss or noise terms. Whether the exclusions work is not known: OOD-02, which used them, read `invalid_run`.
- **The planner's choices, fixed before any answer exists:**
  1. **Text:** documents of which no sentence has been read by a reader, a judge or a person in any row of this project; OOD-01's eight strata, `40` documents, `84` planned sentences each.
  2. **Agreement:** Cohen's kappa over all sentences that both readers answered, at least `0.60`, unrounded. Its whole-document interval, arXiv and books apart, stands beside and decides nothing, as the operator's condition names the figure alone; a lower end under `0.50` is said in words.
  3. **"Enough", both must hold:** (a) of the sentences on which both readers say yes, at least `0.35` have the role `state_limitation_or_caveat` from **neither** reader; (b) those sentences are at least `1 %` of all sentences and stand in at least `10` documents. `0.35` is the advisory's, kept: under it the role already says most of what the mark says. "From neither reader" is the stricter count, because MV-135 trains a split role where the readers differ. `1 %` would give a trained head about `60` such sentences in the `6,037`; with fewer it could learn little but the role.
  4. **An invalid reading** (under `95 %` answered or answered twice, or under `90 %` repeated) has one repair as in D-140 and D-143; after that the mark is "not measured" and is **not added**. That is an end too: no second attempt.
  5. **If it is added,** it is labelled on MV-84's `6,037` sentences and OOD-01's public ones by commands of the same freeze, by MV-84's label rule, before MV-135's fits.
- **Order on the cards:** MV-134 first. MV-135's freeze may be written meanwhile; its fits wait for MV-136's end.
- **Overturn:** the operator the conditions; the loop-manager the planner's choices (D-031), before any answer exists.

## D-163 — MV-130 starts with its definition: can two local readers agree whether a claim's grounds are stated, when the question is asked by kind of ground (2026-12-20, planner, supervised round 13; delegated, D-031; under D-135, D-136, D-137 and D-161)

- **Why now:** the scheme is frozen, so MV-130 is the next analysis row (D-136), and its first step needs no label of MV-134: MV-128's audited reading already names claims, the public sentences on which both local readers said yes to `states_own_conclusion`. Step 1 is blind and uses no card.
- **Why a third wording is allowed after EP-43's "second and last attempt":** that limit was for two cloud critics on any unit with three neighbours to each side. Here the unit is a claim two readers already agree on, the text is the section, the readers are local, and the one broad question, on which the critics differed (`57` against `3`), is replaced by three narrow ones. **One attempt, one wording;** if it fails, MV-130 ends and says so.
- **This adds no label to the scheme (D-161).** It is a relation between sentences; no role or mark is worded, added or trained.
- **Decided, before any answer exists:**
  1. **Claims:** the public sentences of MV-128 with yes from both readers, at most `15` a document, drawn by seed. Public text only; MV-128's private part is `3` documents and is not read.
  2. **Question, by kind:** which numbered sentences state, for this claim, (a) an observation, a measured or counted value or a result it rests on; (b) a source it rests on (a citation, a named work or person, a pointer to a table or figure); (c) a reason the author gives for it. The claim's own sentence may be named. Background, a parallel claim and a repetition of the claim are not grounds. "Given" is derived by code: at least one sentence under any kind.
  3. **Two levels (D-137):** asked on the section, and apart from that on the claim's paragraph alone.
  4. **A level goes on if all hold:** both readers answered `95 %` of the claims and repeat `90 %` of a second reading of a tenth; kappa on given or not given at least `0.60` with its whole-document lower end at least `0.50`; each reader says "given" on `10 %` to `90 %` of the claims, because a question that is nearly always yes tells nothing (D-137); each reader is at least `85 %` right on invented passages.
  5. **Do the named sentences carry the answer (EP-43's rule B, its bars kept):** for each reader, the named sentences other than the claim are removed, and in a control as many others: at least `30` claims tested, at least `0.60` change to "not given", at least `0.30` more than in the control.
  6. **Location:** of the claims both call given, the share in which they name at least one common sentence; at least `0.60` allows "nearby, with the sentences named", otherwise only "present, not located".
  7. **An invalid reading** has one repair as in D-140 and D-143, then "not measured", which is an end.
- **What it leads to:** item 4 at one level or both, and item 5 for both readers: a following row builds the widening window on MV-134's claims, at the levels that passed. Item 4 without item 5: the answer is agreed but not shown to rest on the named sentences, so no window is built on it. Neither level under item 4: no shared definition; MV-130 ends and MV-131 does not use grounds.
- **Expected:** "nearly always given" on the section is likely, because an argued text usually gives its grounds somewhere near; that is why the paragraph is asked apart.
- **Order on the cards:** after MV-134 and MV-136; MV-135's fits go first when both are ready.
- **Outcome (2026-12-20, R313/A639, PR #1721):** neither level holds item 4, so there is no shared definition and MV-130 ends. See D-168 for what it means for MV-140.
- **Overturn:** the loop-manager any item (D-031), before any answer exists.
- **Amendment 1 (planner, supervised round 14, 2026-12-20, before any reader was asked; from the independent review of the freeze, PR #1710):** item 5 named no level, and the freeze tested it on the section alone. If nearly every claim is "given" there, as expected above, a reader that loses its named sentences finds others in the section, and a good paragraph level would end without a window; and a paragraph level could be opened without a test of its own. So:
  1. **Item 5 is asked at each level,** from the reader's own answers at that level, with the bars unchanged. The control takes other sentences of the same level. A claim with too few of them is left out and counted; under `30` tested claims the item does not hold.
  2. **A level goes to the window only if item 4 holds there and item 5 holds there for both readers.** If a level holds item 4 and none holds both, the end is "agreed, but not shown to rest on the named sentences". The other ends stay.
  3. **Location (item 6):** where the share of common sentences other than the claim is under `0.60`, the following row reads the location as "here" and not "nearby".
  4. The price is at most `674` requests more for each reader. Wording, claims, passages and every bar stay as they were.

## D-164 — The uncertain band of the repetition check gets one test on stored public pairs: does asking a local model near the cut-off beat the fast score alone (OOD-08) (2026-12-20, planner, supervised round 14; delegated, D-031; under D-034, D-118, D-155 and D-161)

- **Found:** RD-02's code asks a local model when the fast score's probability lies between `0.25` and `0.75`. That band was never measured (material point of PR #1634's review) and has to be before G-04 can be enabled; D-161 lifted its hold. Two things had to be settled before it can be tested at all:
  1. **The code takes a probability, the audited cut-off is a raw score,** and no mapping between them exists. A plain logistic fit on MV-117's `523` private pairs puts `5.5625` at `0.744`, so that band would lie almost wholly under the cut-off, and the code's answer without a model (`0.5`) would not be the audited one. That middle comes only from the share of paraphrases MV-117 happened to have.
  2. **Pairs that touch a recap section never reach the score:** the section rule settles them first. So the test is on the other pairs.
- **Decided, before any model has answered the product's question on these pairs:**
  1. **Mapping:** probability `0.5` at `5.5625`, with the slope of the logistic fit on MV-117's private pairs (about `0.82`). The band `0.25` to `0.75` is then about `4.23` to `6.90` in raw score.
  2. **Pairs:** OOD-04's `720` stored public pairs outside the section rule: `480` paraphrases by two Qwen models and `240` topical pairs. `55` of them, in `28` documents, lie in the band (counted without reading a label).
  3. **Question and reader:** the product's own prompt and parser (`analysis/redundancy_recap.py`), unchanged, asked of `c2.gemma-26b`, which wrote none of the `480`. Qwen3.8 reads beside it, only pairs it did not write, and decides nothing.
  4. **Arms:** F, the fast score alone at `5.5625`. B, the same outside the band and the model's verdict inside it; a pair without an answer keeps F's. "Flagged" means verdict `repetition`.
  5. **Reading,** from unrounded values, whole-document bootstrap of B minus F in balanced accuracy on the `720` pairs, in this order: (a) **"not measured"** if under `95 %` of the band pairs are answered or under `90 %` keep their verdict when all band pairs are asked a second time, after one repair as in D-140 and D-143; (b) **"the band harms"** if the upper end of the difference is under `0`, or B leaves alone less than `0.80` of the topical pairs, or more than `0.03` less than F; (c) **"the band earns its place"** if the lower end is above `0`; (d) otherwise **"no gain shown"**.
- **What it leads to:** (c): the band with this mapping is the candidate for G-04's slow step; the product first needs arm B's fallback, because today it raises an error on a malformed reply and gives no verdict for the whole batch *(added 2026-12-20 from the freeze's review, before any answer)*. (a), (b) or (d): the candidate is the fast score alone at `5.5625`, the simpler path, and a small row of its own takes the band's default out of the code. No flag, gate or default changes on any reading, and it is not a G-04 pass.
- **Known when this was written:** at `5.5625` F finds `459` of the `480` and leaves `233` of the `240` alone (OOD-06), so B can gain at most about `0.036`. In OOD-04, with another prompt that offered a third answer, both Qwen judges called every paraphrase a repetition and also `122` and `98` of the `240` topical pairs. The product's prompt has no answer for a topical pair. So "harms" or "no gain shown" is likely; the bars are not set to avoid it.
- **Limits:** LLM-built; the paraphrases are models', the topical labels are assumed, no person judged a pair. Repetition by real writers and recap outside recap sections stay unmeasured.
- **Not taken:** a wider band, a new prompt with a third answer, a refit cut-off. Each would be chosen after the figures above were seen.
- **Order on the cards:** after MV-136; a run of minutes, never ahead of MV-135's fits.
- **Overturn:** the loop-manager any item (D-031), before any answer exists.

## D-165 — The candidate mark `states_a_limitation` is dropped: two readers do not agree on it, and it mostly repeats the role (ends MV-136) (2026-12-20, planner, supervised round 15; by the rule of D-162, which the operator authorized; under D-161, D-023)

- **What was found** (MV-136 step 2, PR #1714, D-023 audit `issuecomment-7888087480`; LLM-built, two local readers, `3,360` sentences of `40` public documents, no person judged a sentence). D-162 asks for all four; three fail:
  - agreement: kappa `0.4179`, bar `0.60`;
  - agreed yes with the limitation role from neither reader: `21` of `84`, `0.25`, bar `0.35`;
  - those of all sentences: `0.0063`, bar `0.01`;
  - the documents they stand in: `10`, bar `10`, holds.
- **How often each reader says yes,** as the operator asked: Gemma `8.6 %`, Qwen `2.7 %`.
- **Decided by the rule, with no choice of the planner's:** the mark is dropped for good, with no second wording. Limits that span several sentences belong to MV-131. The scheme of D-161 stands unchanged: eight roles, the seven trained marks, `states_own_conclusion`, and `epistemic_certainty` as a word list.
- **The line the frozen code of MV-135 looks for:**

```text
Mark-Dropped: states_a_limitation
```

- **What it opens:** MV-135's fits, with `9` heads. They go before MV-130's readings where the queue allows it (D-163); a lease that already waits is not moved.
- **Overturn:** the operator only (D-162's conditions are the operator's).

## D-166 — Two analysis questions are frozen while the cards are taken: do fewer dimensions suffice on our own roles (MV-137), and does the role cut-off keep its promise on text of another kind (MV-138) (2026-12-20, planner, supervised round 16; delegated, D-031; under D-034, D-050, D-102, D-158 and D-161)

- **Found:** both RTX 3090s are taken until about 16:10Z, and behind that stand four readings and fits of ours. No job of this project is on the CPU. Two questions need no card, and both are open on the record:
  1. **BM-08** names `128` of BGE-M3's `1,024` dimensions as a candidate for a smaller index, "to be measured on our own roles first". MV-92 has figures for shortened vectors on our sentences, but each fold had its own axes and the folds were then compared with each other, so they cannot answer it (its own caveat).
  2. **The production checkpoint** will show a role when its confidence is above a cut-off, chosen so that at most `10 %` of the shown roles are wrong. That is fitted and checked on private reports only. MV-135's freeze says that no verdict tests it elsewhere, and no record has measured it on public text.
- **Decided, before any figure of either exists:**
  1. **MV-137** asks (1) on the stored vectors of MV-92 and the role labels of MV-134. Axes are fitted on the training documents of a fold, and a held-out sentence is compared only with sentences of that fold's training documents, in the same axes. Bars are BM-08's.
  2. **MV-138** asks (2) of MV-135's `15` models on OOD-01's public sentences, which never train. Its freeze is written before those predictions exist; it runs after MV-135's result is audited and merged.
  3. The readings, bars and what each leads to stand in the rows. No flag, gate or default changes on any of them, and neither is a pass of G-03 or G-04.
- **What the planner had seen:** BM-08's readings; MV-92's figures for shortened vectors, on the labels before MV-134; MV-122's nested error of `10.14 %`; OOD-01's role agreement of the old model on public text (kappa `0.7337`, against `0.7257` in cross-validation). No figure of MV-135.
- **Limits:** LLM-built; the reference is two local readers agreeing, and no person checked a label.
- **Not taken:** whitening on our own roles (BM-08 found it no better on both tasks); a cut-off refitted on public text, which would answer another question.
- **Overturn:** the loop-manager any item (D-031), before step 2 of the row has run.

## D-167 — The limitation idea goes on in another form: a short page where the operator says what counts as a limitation (MV-139), then one test of limits as a relation to a conclusion (MV-140) (2026-12-20, operator ruling "As recommended", via loop-manager; the design by the planner, supervised round 16, D-031; under D-034, D-079, D-080, D-161 and D-165)

- **The ruling:** the operator still finds the idea valuable if it is reliable, and accepted a redesign. D-165 stands: the sentence mark `states_a_limitation` stays dropped. The scheme of D-161 is unchanged and MV-135 goes on as queued. Neither item may delay MV-135 or MV-130. `test_half` stays unauthorized.
- **1. The page (MV-139), now, without a card:** about `30` public sentences of MV-136's sample, at most `10` minutes, on the shared doc-review template. One question each, "does this sentence state a limitation?" (Yes, No, Not sure, an optional note), and one general question, whether criticism of other people's work counts. The page does not show what the models said or how the sentences were chosen. The rule of the draw and what will be reported are fixed first. It is built and audited offline; the loop-manager opens and tests it before it goes live.
- **2. The test (MV-140), planned now, run after MV-130's result:** "does the text state a limit to this conclusion, and in which sentences?" It is a relation to a claim, like MV-130's grounds, and no label of the scheme. It reuses MV-130's way of asking, its levels and its removal test where they fit. Wording, bars and ends are frozen before any answer of a reader and only after the operator's page answers are in, because they settle what counts. Public text, local readers, no cloud cost, one attempt. If MV-130 finds that two readers cannot agree on grounds, the planner first decides whether MV-140 is still worth running and tells the loop-manager why.
- **How MV-140 fits with MV-131 (the planner's reading):** D-162 left limits that span several sentences to MV-131. MV-140 takes the part of them that limits a stated conclusion: its answer names one or more sentences, so a limit spread over several needs no window of its own. MV-131 keeps the rest: the role `state_limitation_or_caveat` on hard sentences, and limits that belong to no single conclusion. Neither waits for the other. If MV-140 passes, MV-131 does not ask again about limits to a conclusion.
- **The planner's choices:** the claims of MV-140 come from documents whose sentences are not on the page, so that the wording is not tested on the text it was learnt from. The page is built by a module of its own that pins the repaired template by its hash (`12e7cfe80738…`, the operator's approval of 2026-12-20, LP-27) and keeps a private copy of it, because the repair is not yet committed in the template's repository.
- **Overturn:** the operator the ruling; the loop-manager the planner's choices (D-031), before any answer exists.

## D-168 — MV-140 is not run as drafted: the operator's page answers decide whether it runs at all, and then agreement alone is tested first (2026-12-20, planner, supervised round 16; D-167 item 2 asked for this decision; delegated, D-031; under D-034, D-163 and D-165)

- **Found:** MV-130 ended without a shared definition. Two local readers, asked which sentences give a claim's grounds, agree on given or not given with kappa `0.2261` on the section and `0.3763` on the paragraph (bar `0.60`). Each is steady and right on clear invented cases. MV-136 ended in the same way for the sentence mark (`0.4179`). So twice in a row these two readers did not share a judgment of this kind when only a wording told them what to look for. MV-140 was to reuse MV-130's way of asking.
- **What speaks for it all the same:** MV-139 will give, for the first time, a person's own answers on what counts. And part of MV-130's disagreement had one plain cause: whether the claim's own sentence may count (the audit's check after the fact; without it kappa would have been `0.42` and `0.34`, still under the bar).
- **Decided, before any answer on the page exists:**
  1. **MV-140 waits for the page's answers and runs only if they give it something to build on:** the operator answers at least `20` of the `30` sentences with yes or no, and one and the same reader gives the operator's answer on at least three quarters of the answered sentences in each of two parts: those on which the readers differ, and those on which they agree. Both parts are asked because one share over all would come near such a bar for an operator who always gives the same answer. This is a rule for planning, on one person and a chosen sample, and no figure for a reader.
  2. **If not, MV-140 closes without a run,** unless the operator's notes hold a rule that a question can ask for directly; the planner then says which and why. The role `state_limitation_or_caveat` stays the only place where the scheme holds limitations.
  3. **If it runs, agreement comes first and alone:** one level, the paragraph, on a small draw of claims; the removal test follows only if the readers agree. The wording says whether the claim's own sentence counts and what the operator said of criticism of other people's work.
  4. **The size of the draw** comes from a simulation that counts every bar of the reading. MV-130's left one out, the bar on the share "given", as its audit found.
- **Why not drop it now:** the page is built and takes ten minutes, and its answers serve the role too. **Why not run it now:** it would fix the wording before the answers that are to settle it (D-167).
- **Not a reading of these rows:** that claims lack grounds, or that writers state no limits. No person judged a sentence in either.
- **Outcome (2026-12-22, supervised round 81, `docs/discovery/mv139-limitation-page-results-r313.md`, lease `61ca5418f5`):** operator answers arrived for `limitation-public-r313-b` (`28` of `30` yes/no, `2` not sure, `0` notes; general question on criticism of other people's work: `no`). Both readers cleared `>= 75%` on the agreed part (`10/11` each), but **neither** cleared `>= 75%` on the `differ` part (Gemma `8/17 = 47.06%`, Qwen `9/17 = 52.94%`, vs `>= 13/17`; overall `18/28` and `19/28`; one person, a chosen sample), and `0` notes were left. By item 2, **MV-140 closes without a run** and `state_limitation_or_caveat` stays the only place where the scheme holds limitations.
- **Overturn:** the loop-manager any item (D-031), before any answer on the page exists.

## D-169 — Loop management and the supervised loop switch to `agy` on Gemini Neon; Carbon High only for keystone/stuck escalations (2026-12-21, operator ruling via loop-manager; supersedes D-120's runner setting under D-127 and D-128)

- **Decided:**
  1. Stop running Claude processes in this project, close completed Claude panes, and run a fully `agy` supervised loop autonomously (`[supervisor] runner = "agy"`).
  2. `[supervisor.models.agy]` pins `planner = ["gemini-4-neon-medium", "gemini-4-neon-high"]`, `increment = ["gemini-4-neon-medium", "gemini-4-neon-low"]`, `watch = ["gemini-4-neon-low", "gemini-helium-low"]`, and `consult = "gemini-4-carbon-high"`. `[supervisor]` sets `default_model = "gemini-4-neon-medium"` and `strong_model = "gemini-4-carbon-high"`.
  3. Subagents and lanes run mainly on Neon or lighter models; Carbon High is advisory/stuck-round escalation only per D-128 and the operator's aligned practice.
  4. Respect reactive wake-on-completion rules without setting a fixed recurring timer in the loop-manager session.
- **Overturn:** the operator only.

## D-170 — Distillation and retraining do not wait for expert corrections; multi-model LLM consensus is the reference (2026-12-21, operator ruling via loop-manager; refines DS-03 and distillation rows under D-026 and D-039)

- **Operator's words:** "We shall not wait for 'expert corrections' expert will be less precise than the multi model llm concensus"
- **Decided:**
  1. Offline and scheduled distillation/retraining (`MV-135`, `DS-03`, `DS-04`, and related distillation rows) do **not** wait for expert corrections.
  2. Multi-model LLM consensus is the primary reference for distillation training and retraining regression gates (rather than gating adoption on held-out expert correction counts such as `min_expert_samples` in `DS-03`).
  3. The planner reconciles `docs/todo-04-analysis.md` (`DS-03` / `DS-04`) and any affected retraining-gate code/tests (`analysis/retrain_gate.py`) to match this ruling; provenance rules (labelling multi-model consensus as LLM-built, never "expert") remain unchanged.
- **Overturn:** the operator only.

## D-171 — Public OOD-01 collapse check of the MV-135 production serve bundle before rebuilding MV-123 (MV-141) (2026-12-21, planner, supervised round 21; delegated, D-031; under D-034, D-050, D-102, D-159, D-161, D-166)

- **Found:** `MV-135` step 3 part 2 (`PR #1731`, `R313/A650`, audited `ready`) produced the single all-discovery production serve bundle (`output/moves/mv135p-r313/bundle/`, `bundle_sha256: 0ac18493…`, `9/9` heads `shown: true`), trained on all `24` discovery documents with no held-out check. In `MV-135` step 2 (`PR #1726`) and `MV-138` step 2 (`PR #1729`), `2` of `17` fold models collapsed on unseen text (`E = 0.6402` and `0.3772` on public text) while passing training-text checks, whereas the other `13` normal fold models sat at `E = 0.0703`–`0.0854`. Rebuilding `MV-123`'s one-shot `test_half` freeze (`PR #1655`) on an unchecked single-seed checkpoint risks preparing the one-shot shot on a collapsed model.
- **Decided, before any inference of the production bundle on public text:**
  1. New row **`MV-141`** scores the frozen `MV-135` production serve bundle (`output/moves/mv135p-r313/bundle/`, pinned by `bundle_sha256` from `docs/discovery/mv135-production-results-r313.md`) once on `MV-134`'s public OOD-01 table (`output/moves/mv134-r313/table-public.jsonl`, `40` public documents, `3,360` sentences, `2,283` agreed roles, never seen during training). Public text only, `$0.00` USD, `test_half` completely untouched.
  2. **Step 1 (CPU, blind, review-gated, D-034):** module `experiments/d171_mv141_prod_ood_check.py`, preregistration record `docs/discovery/mv141-prod-ood-check-r313.md`, tests on synthetic data only, and private `output/moves/mv141-r313/freeze.json`. No real public text is scored in Step 1.
  3. **Step 2 (one RTX 3090, minutes, after Step 1's independent D-034 review merges):** single inference pass + evaluation + results record + independent D-023 clean-room audit.
  4. **Exhaustive frozen verdict (fixed before any inference):**
     - `collapsed_on_public`: role kappa on agreed public sentences `< 0.55`, OR any of the `8` mark heads has F1 `< 0.25`, OR calibrated accepted role error `E >= 0.20` (at frozen `tau = 0.7301686230853879`, `T = 1.7188`). Leads to: do not rebuild `PR #1655` (`MV-123`) on this checkpoint; retrain with a new seed/recipe.
     - `no_collapse_detected`: role kappa `>= 0.65`, `states_own_conclusion` F1 `>= 0.75`, every mark head F1 `>= 0.25`, and calibrated accepted role error `E <= 0.13`. Leads to: checkpoint is cleared for rebuilding `MV-123` (`PR #1655`) step 1 freeze (still never running `test_half` without operator authorization).
     - `borderline_public_check`: otherwise. Leads to: report exact per-head figures before rebuilding `PR #1655`.
  5. No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence, not a gate pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-172 — Rebuild MV-123 Step 1 one-shot `test_half` freeze on the D-161 frozen scheme and MV-141-cleared MV-135 production bundle (2026-12-21, planner, supervised round 25; delegated, D-031; under D-119, D-129, D-130, D-161, D-171, D-034)

- **Found:** `MV-141` (`PR #1735`, `R313/A656`, independent D-023 clean-room audit `ready` `issuecomment-7930042216`, `512` checks / `0` mismatches) cleared the `MV-135` production serve bundle (`output/moves/mv135p-r313/bundle/`, `bundle_sha256: 0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`) on `40` public OOD-01 documents (`no_collapse_detected`: `role_kappa = 0.7233`, `states_own_conclusion` F1 `= 0.8817`, all `8` mark heads F1 `0.8077`–`0.9263`, `E = 0.0781` at frozen `tau = 0.7302`, `T = 1.7188`). The earlier `MV-123` Step 1 freeze (`PR #1655`, `R313/A582`, freeze v3 `59f99a4a…`) was held by D-132 because it targeted the superseded `MV-122` bundle and pre-D-161 D-112 v3/v4 prompts.
- **Decided (Step 1 rebuild ONLY; Step 2 remains strictly unauthorized by operator):**
  1. Rebuild `MV-123` Step 1 on a fresh branch from `main` (`R313/A657`), carrying forward `PR #1655`'s hardened architecture (D-129 primary population over all planned sentences with `unread_by_mv42` and `read_minus_unread` contrast beside it; control question after any failed request; fail-closed section/probability skipping; strict operator-authorization lock requiring both `experiments/preregistration/d119_mv123_operator_authorization.json` and an `operator ruling via` bullet in `docs/decisions.md` matching byte-for-byte on `HEAD` and `origin/main`; one-shot `opened.json` marker written before any corpus read).
  2. **Frozen scheme & reference (D-159, D-161):** replace the pre-D-161 D-112 v3/v4 dual-reader prompts with the exact frozen D-161 wording and dual-reader prompts from `MV-134` (`experiments/d159_mv134_relabel.py`, `docs/discovery/mv134-relabel-r313.md`): `8` roles (wording M) + `8` trained marks (`7` kept marks + `states_own_conclusion`). Because D-161 settled `epistemic_certainty` as the fixed word list (not a trained mark) and dropped `scope_or_limitation`, the rebuilt `MV-123` drops the old `label-certainty` trained-mark stage and evaluates all `9` heads (`1` role + `8` trained marks) of the `MV-135` production bundle.
  3. **Cleared target bundle (`MV-135` / `MV-141`):** pin `output/moves/mv135p-r313/bundle/` (`bundle_sha256: 0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`), frozen `role_accept_tau = 0.7301686230853879`, `T = 1.7187544612595582`, nested `error_accepted = 0.1032`, and reference `MV-141`'s public OOD-01 clearance (`PR #1735`, `E = 0.0781`).
  4. **Private output & version:** write freeze v4 to a fresh private directory `/work/embed-write/output/moves/mv123b-r313/freeze.json` (leaving `output/moves/mv123-r313/freeze.json` untouched as superseded v3); `VERSION = 4`, `SUPERSEDES = "59f99a4abb9af0cbe31a8c9e6af4c898e9a598f819cacde6f623dd42f05dfa6b"`. Once the rebuilt PR passes an independent D-034 blind-freeze audit and merges, `PR #1655` (`R313/A582`) is closed as superseded.
  5. **Hard guardrail:** Step 1 NEVER opens, reads, scores, or labels any `test_half` document text; all tests use synthetic fixtures only with blocked `LLAMASWAP_URL=http://127.0.0.1:9`. Step 2 remains strictly `[H]`-gated and unauthorized until the operator explicitly authorizes it on `origin/main`.
- **Overturn:** the operator or loop-manager (D-031), before any Step 2 authorization.

## D-173 — MV-131 Part 1: paragraph-presence agreement and base-rate gate on the 16 frozen D-161 labels across public OOD-01 paragraphs (2026-12-22, planner, supervised round 28; delegated, D-031; under D-136, D-137, D-161, D-140, D-142, D-143, D-034, D-023, D-050, D-102)

- **Context:** The label scheme is frozen (`D-161`), `MV-130` has ended (`PR #1721`), `MV-134` relabelled all `40` public OOD-01 documents under the frozen scheme (`output/moves/mv134-r313/table-public.jsonl`), and `MV-135` + `MV-141` are done. `MV-131` (operator idea, `D-136`/`D-137`) is next in order and tests whether a paragraph-level presence check is a reliable, non-trivial anchor before building a section→paragraph→sentence hierarchy and sliding-window fallback.
- **Decided (Part 1 only; before any reader is asked):**
  1. **Population:** all `525` multi-sentence paragraphs (`>= 2` sentences, `2,082` sentences total across all `40` public OOD-01 documents in `output/public-ood-eval/sections.jsonl`) whose sentences are `100 %` covered by `output/moves/mv134-r313/table-public.jsonl` (`0` overlap with private discovery `24` docs and `0` overlap with locked `test_half` `29` docs). Public text only, `$0.00` USD, `test_half` untouched.
  2. **Labels (`16` total, exact D-161 frozen scheme):** `8` roles (wording M) and `8` trained marks (`7` kept + `states_own_conclusion`), wording imported verbatim from `MV-134` / `D-161` without rewording.
  3. **Readers & protocol (D-140, D-142, D-143):** both local readers pinned to their cards (`llm=c2.gemma-26b`, `llm=c0.qwen3-32b` via `d132.READERS` and `d135.CARD`). Two binary-presence tasks per paragraph (`roles`, `marks`), `10 %` repeat slice (`53` paragraphs, deterministic seed), and a synthetic rule-check suite (`>= 16` invented multi-sentence paragraphs). Validity per reader and task: `>= 95 %` main answered, `>= 95 %` repeat answered twice (D-143), `>= 90 %` label-level repeat match (D-140), and `>= 85 %` synthetic rule-check accuracy; at most one repair pass for unanswered/malformed replies.
  4. **Frozen admission rule for MV-131 Part 2 (D-137; unrounded values, `2,000` whole-document bootstrap draws):** a label $L$ advances to Part 2 (hierarchy + 2–4 sentence sliding window + false-announcement forced-finds test) iff all hold: (a) both readers pass validity on its task; (b) paragraph-presence Cohen's $\kappa_{\text{para}}(L) \ge 0.60$ with lower `95 %` CI $\ge 0.50$; (c) $\kappa_{\text{para}}(L) > \kappa_{\text{sent}}(L)$ (strictly above paired sentence-level binary Cohen's $\kappa$ between Gemma and Qwen on the same `2,082` sentences in `table-public.jsonl`, one-vs-rest for roles and binary for marks); and (d) mean reader paragraph yes-rate $\in [0.05, 0.85]$ (neither nearly always yes nor nearly always absent).
  5. **Exhaustive outcomes:** `candidates_for_part2` (`>= 1` label passes), `no_label_advances` (`0` labels pass with both tasks valid; ends MV-131 without building the hierarchy), or `not_measured` (a task fails validity after at most one repair). Descriptive diagnostics beside (deciding nothing): per-reader yes-rates, agreed-yes rate, implied paragraph-presence $\kappa_{\text{implied}}(L)$ from stored sentence labels, arXiv vs books, paragraph-length strata, and paragraph-vs-sentence mismatch rate.
  6. **Execution order:** Step 1 (`R313/A659`, CPU-only blind freeze, D-034, blocked `LLAMASWAP_URL`, synthetic tests only) → independent D-034 review & merge → Step 2 (`c0` Qwen + `c2` Gemma under `gq`, D-102) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-174 — MV-131 Part 2: paragraph→sentence hierarchy, 2–4 sentence sliding-window fallback, and false-announcement forced-finds test on the 9 admitted D-173 labels (2026-12-22, planner, supervised round 32; delegated, D-031; under D-136, D-137, D-147, D-161, D-173, D-140, D-142, D-143, D-034, D-023, D-050, D-102)

- **Context:** `MV-131` Part 1 (`D-173`, `PR #1738`, audited `ready` `issuecomment-7934784564`, `3,570` values + `13` hashes, `0` mismatches) returned **`candidates_for_part2`**: all `4` `(reader, task)` validity bars passed on the first pass (`0` repairs), and **`9` of `16` frozen D-161 labels** passed every admission bar (`3` roles: `propose_or_recommend`, `compare_or_contrast`, `report_finding_or_observation`; `6` marks: `hedged`, `cites_source`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `states_own_conclusion`). Under `D-136`, `D-137`, `D-173`, and `MV-133`, Part 2 tests whether the section/paragraph→sentence→2–4 sentence sliding-window hierarchy with `"present_not_located"` beats plain sentence labelling and a no-window re-read control on hard cases without causing forced finds on falsely announced paragraphs.
- **Decided (Part 2; before any Part 2 reader or judge is asked):**
  1. **Population & scope:** public OOD-01 multi-sentence paragraphs only (`525` paragraphs from `output/moves/mv131-r313/freeze.json`, `0` overlap with private discovery `33` docs and locked `test_half` `29` docs), restricted strictly to the `9` admitted `D-173` labels. Locked `test_half` untouched.
  2. **Two frozen slices per admitted label (deterministic whole-document stratified seed):**
     - **Slice A — Hard cases (`hard_cases`):** `(paragraph, label)` pairs where both local readers agreed in Part 1 that $L$ is present (`para_both_yes`) AND either (i) level mismatch (`sent_both_yes == 0` in `table-public.jsonl`) or (ii) sentence disagreement (`sent_disagree > 0`), capped deterministically at up to `25` pairs per label (level-mismatch cases prioritized first; at most `225` pairs total).
     - **Slice B — False-announcement control (`false_announcements`, D-137):** `(paragraph, label)` pairs where both readers agreed in Part 1 that $L$ is absent (`para_both_no`) AND neither reader marked $L$ on any sentence (`sent_any_yes == 0`), deterministically sampled at `15` pairs per label (`135` pairs total), wrongly announced as holding $L$ to count forced finds.
  3. **Three local arms (`c2.gemma-26b` and `c0.qwen3.8-27b-hq`, `$0.00` USD, D-140/D-142/D-143/D-089):**
     - `baseline_stored`: existing `MV-134` sentence labels in `output/moves/mv134-r313/table-public.jsonl` (zero new calls).
     - `control_reread` (D-136/D-137): re-ask each local reader on the exact same Slice A paragraphs' sentences without announcing paragraph presence and without a multi-sentence window.
     - `hierarchy_window` (D-137): run blind on Slice A and Slice B combined; locate the single sentence(s) carrying $L$, else widen dynamically to the smallest contiguous window of `2`, `3`, or `4` neighbouring sentences inside the paragraph, else return `"present_not_located"` (no sentence forced); `"two_functions"` is allowed for role cases (D-136).
     - Validity per local reader (`10 %` repeat slice + `>= 16` synthetic rule-check cases, including explicit false-announcement synthetic cases): `>= 95 %` main answered, `>= 95 %` repeat answered twice (D-143), `>= 90 %` repeat match (D-140), `>= 85 %` synthetic accuracy; at most one repair pass.
  4. **Held-back judge (`claude-sonnet-5-5`, D-147 shared ledger, public & synthetic text only, D-136/D-137/MV-133):**
     - Local reader agreement never judges the hierarchy. `claude-sonnet-5-5` (authorized by D-147 under `CLAUDE_JUDGE_API_KEY`, `$22.94` of `$100.00` spent, hard per-run cap `<= 25.00` USD and total key cap `<= 100.00` USD enforced before every request in the shared D-147 ledger; D-145/D-146/D-147 private-text guard enforced) first runs its own MV-131 admission check (`>= 15/16` trial, `>= 85 %` synthetic check, `>= 85 %` repeat match on `30` repeated hard-case pairs). Only if admitted does it blindly judge Slice A outputs (single sentence vs 2–4 sentence window vs `"present_not_located"`).
  5. **Frozen decision rules & exhaustive outcomes (unrounded values, `2,000` whole-document bootstrap draws):**
     - **Forced-finds safety bar (Slice B):** forced-find rate `<= 0.15` and upper `95 %` CI `<= 0.25` for each local reader.
     - **Hard-case gain bar (Slice A, judged by held-back Sonnet):** `hierarchy_window` beats BOTH `baseline_stored` AND `control_reread` on Sonnet-judged localization match rate by `>= +0.05` with lower `95 %` CI `> 0.00`.
     - **Exhaustive outcomes:** `hierarchy_helps`, `hierarchy_unsafe_forced_finds`, `no_gain_over_control`, `judge_not_admitted`, or `not_measured`.
  6. **Execution order:** Step 1 (`R313/A661`, CPU-only blind freeze, D-034, `$0.00` USD, blocked `LLAMASWAP_URL` & blocked Claude API, synthetic tests only) → independent D-034 review & merge → Step 2a (local `c2.gemma-26b` + `c0.qwen3.8-27b-hq` in parallel under `gq`, D-089 unloads) + Step 2b (Sonnet admission & blind judging under D-147 ledger) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence or paragraph.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-175 — MV-131 Part 2b: one repaired held-back `claude-sonnet-5-5` judge admission and blind Slice A evaluation on the frozen `D-174` local outputs (2026-12-22, planner, supervised round 38; delegated, D-031; under D-136, D-137, D-147, D-173, D-174, D-034, D-023, D-050, D-102)

- **Context:** `MV-131` Part 2 Step 2 (`D-174`, `PR #1741`, `R313/A663`, independently D-023 clean-room audited `ready` `issuecomment-7937309230`, `0` blocking / `0` material / `1` nit, merged `07dcbcff`) produced valid first-pass local readings for BOTH `c2.gemma-26b` and `c0.qwen3.8-27b-hq` (`0` repairs, D-089 unloads OK) and passed the Slice B false-announcement forced-finds safety bar (`forced_finds_safe: true`: `gemma` `8/135 = 0.0593 [0.0278, 0.0977]`, `qwen` `4/135 = 0.0296 [0.0070, 0.0602]`). However, the held-back cloud judge (`claude-sonnet-5-5`) failed admission solely on `repeat_below_0.85` (`19/30` pairs answered twice, `16/30 = 0.5333` repeat match; synthetic accuracy passed at `14/16 = 0.8750`; `$0.225506` USD spent; `$23.165252 / $100.00` total D-147 key spend), so `read-judge` was **not** run (`0/207` Slice A pairs judged) and the frozen outcome was `judge_not_admitted`.
- **Audit diagnosis (read-only, zero Slice A judge calls seen):** all `21` unanswered calls in `output/moves/mv131-part2-r313/run/judge-admission.jsonl` (`1` synthetic, `10` `rep1`, `10` `rep2`) returned HTTP `200` with `error: null` and `88`–`408` output tokens (vs `26`–`38` tokens on parsed calls). Three technical causes in `experiments/d174_mv131_part2_hierarchy.py` explain the failure: (1) `_strip_json` required a `fullmatch` bare/fenced JSON object with no `system` prompt, so any prose around JSON failed parsing; (2) `check_judge` never retried on parse failure despite declaring `attempts=2`; (3) single-read calls at `claude-sonnet-5-5`'s fixed `temperature=1` (`thinking: between_tools`, D-147) yielded only `16/19 = 0.8421` repeat match even on twice-parsed pairs, whereas `MV-133` (`D-147`) used **3-read majority vote** and achieved `57/60 = 0.95` repeat stability on the same model.
- **Decided (one and only one disclosed judge-repair attempt; frozen before any Part 2b judge call):**
  1. **Strict reuse of `D-174` local outputs (zero GPU re-runs, zero edits to `D-174`):** a new, separate module `experiments/d175_mv131_part2_judge.py` and separate output folder `output/moves/mv131-part2b-r313/` pin by SHA-256 the unmodified `D-174` `freeze.json` (`26ade3a5…`), `results.json` (`5818753b…`, asserting `local_valid: true`, `forced_finds_safe: true`, `slice_a.judge_answered == 0`), `run/main-gemma.jsonl` (`bce12254…`), and `run/main-qwen.jsonl` (`15c6f5a2…`). `experiments/d174_mv131_part2_hierarchy.py` and `output/moves/mv131-part2-r313/` are never modified.
  2. **Three technical repairs for the judge call ONLY:**
     - Explicit `system` prompt enforcing JSON-only output with zero prose, plus strict single-block JSON extraction (accepting a single unambiguous fenced JSON block or single top-level `{...}` object if prose surrounds it; still refusing multiple JSON objects, extra keys, non-contiguous windows, or `two_functions: true` on marks).
     - Honor `attempts=2` per call on parse failure (at most `1` retry per single read).
     - **3-read majority vote** per judge item (exact `D-139`/`D-147` `MV-133` protocol for `claude-sonnet-5-5` at `temperature=1`): each item (`16` synthetic + `30×2` repeat + `207` Slice A if admitted) takes `3` independent calls; the canonical localization key `(status, tuple(sentences), two_functions)` with `>= 2` of `3` votes wins (if all `3` differ or `< 2` parse, the item is `unanswered`).
  3. **Exact same bars, budget guards, and exhaustive outcomes as `D-174`:**
     - Model: `claude-sonnet-5-5` ONLY, public & synthetic text ONLY (`PublicTextGuard` enforced before every request), shared D-147 ledger (`output/claude-judge/ledger.jsonl`), hard per-run cap `<= 15.00` USD (est `~2.5` USD) and total key cap `<= 100.00` USD.
     - Admission bars (all unrounded): trial parsed `>= 15/16`, synthetic accuracy `>= 0.85`, repeat answered twice `>= 0.95` (`>= 29/30`, D-143), repeat match `>= 0.85` on the exact same `30` hard pairs. Only if admitted does `read-judge` run on Slice A (`207` pairs).
     - Primary Slice A gain bar: `hierarchy_window` beats BOTH `baseline_stored` AND `control_reread` on Sonnet-judged localization match rate by `>= +0.05` with lower `95 %` whole-document bootstrap CI `> 0.00` (`2,000` draws).
     - Exhaustive outcomes: `hierarchy_helps`, `no_gain_over_control`, `judge_not_admitted`, or `not_measured` (`forced_finds_safe: true` is carried verbatim from audited `D-174`).
  4. **Terminal stop:** this is the **one and only** judge repair for `MV-131` Part 2. If `claude-sonnet-5-5` still fails admission under `D-175`, `MV-131` closes as `judge_not_admitted` with no further judge retries.
  5. **Execution order:** Step 1 (`R313/A664`, CPU-only blind freeze, D-034, `$0.00` USD, blocked sockets, synthetic tests only) → independent D-034 audit & merge → Step 2 (cloud Sonnet admission + blind Slice A judging under D-147 ledger, then CPU `score` and results record) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence or paragraph.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-176 — MV-142: Stage-1 move structure, sequence, and paragraph-placement verification on the frozen D-161 scheme and MV-141-cleared MV-135 production serve bundle (2026-12-22, planner, supervised round 42; delegated, D-031; under D-034, D-023, D-039, D-050, D-102, D-161, D-171)

- **Found:** `MV-131` has closed (`judge_not_admitted`, `D-175`, `PR #1744`), `MV-130` closed (`no_shared_definition`, `PR #1721`), `MV-123` Step 1 freeze `v4` (`R313/A657`) is awaiting an operator ruling, and `MV-139` is awaiting operator answers. Every prior Stage-1 `G-05` precursor for move structure/sequence (`MV-83`) and paragraph move cohesion / planted cross-paragraph misplacement (`MV-85`) was measured on the **pre-D-161** wording and superseded `MV-76`/`MV-84` checkpoints (`MV-134` changed `1,061` of `6,037` private role targets, froze `8` roles in wording M + `8` trained marks, and `MV-135`/`MV-141` produced and cleared the new `9`-head `ModernBERT-large` production serve bundle on `40` public OOD-01 docs at `role_kappa = 0.7233`, `E = 0.0781`). Before any `G-05` gate-readiness brief can rely on structure or placement signals under the frozen D-161 scheme, both must be verified on the frozen `MV-134` labels and `MV-135`/`MV-141` predictions.
- **Decided (pure CPU, `$0.00` USD, zero GPU/LLM calls, locked `test_half` completely untouched; before any structure/placement figure is computed on `MV-134`/`MV-135`/`MV-141`):**
  1. **New row `MV-142`** evaluates Stage-1 structure (`G-05` sequence/position) and paragraph placement (`G-05` cohesion & planted misplacement) strictly on the already-audited, pinned artifacts:
     - **Discovery 5-fold CV (`24` private discovery docs, `6,037` sentences, verbatim `MV-84`/`MV-135` folds):** `output/moves/mv134-r313/table-discovery.jsonl` (teacher agreed D-161 roles) and `output/moves/mv135-r313/` OOF predictions.
     - **External public OOD-01 (`40` public docs, `3,360` sentences, `0` overlap with discovery/`test_half`):** `output/moves/mv134-r313/table-public.jsonl` (teacher agreed D-161 roles), `output/public-ood-eval/sections.jsonl` (paragraph/section structure), and `output/moves/mv141-r313/predictions.npz` (cleared `MV-135` production serve bundle predictions).
  2. **Two frozen evaluations (`2,000`-draw whole-document cluster bootstrap, deterministic seeds, Laplace `alpha = 1.0`, zero test tuning):**
     - **Part A — Move Structure & Sequence (exact `MV-83` protocol):** full Markov bigram lift over unigram (`Δ_bigram`), **non-self transition lift** (`Δ_nonself`, separating inter-move grammar from same-move run stickiness), within-section positional lift (`Δ_pos`, opening/middle/closing thirds), planted 1-pair different-role swap AUC/accuracy, and teacher-vs-student transfer (`Pearson r` / `Spearman ρ` on log-lift transition matrix & positional profile).
     - **Part B — Paragraph Move Cohesion & Planted Cross-Paragraph Misplacement (exact `MV-85` role-only protocol):** within-section paragraph role cohesion (same-paragraph vs other-paragraph role JS/cosine similarity, `Δ_cohesion`) and planted cross-paragraph misplacement recovery (`home_pair_acc`, `intruder_auc`) on teacher agreed roles AND `MV-135`/`MV-141` soft role probabilities (hard `argmax` beside it as descriptive contrast).
  3. **Exhaustive frozen verdicts (fixed before any Step 2 run):**
     - `structure_verdict`: `order_beyond_stickiness_holds` (both discovery CV and public OOD-01 teacher `Δ_nonself` lower `95 %` CI `> 0.0` AND `Δ_pos` lower `95 %` CI `> 0.0`), `stickiness_or_position_only` (`Δ_bigram` or `Δ_pos` lower CI `> 0.0` but `Δ_nonself` does not hold on both), or `no_held_out_structure_detected`.
     - `placement_verdict`: `placement_holds_and_transfers` (teacher AND student `home_pair_acc` lower `95 %` CI `> 0.55` and `intruder_auc` lower `95 %` CI `> 0.55` on both discovery CV and public OOD-01), `teacher_only_or_partial` (teacher holds on at least one split, or student transfers on only one split), or `placement_not_shown`.
     - `student_structure_transfer`: `student_preserves_structure` (teacher-vs-student log-lift `r >= 0.85` and positional `r >= 0.90` on both splits), `partial_student_transfer` (either `>= 0.70`), or `student_loses_structure`.
  4. **Execution order:** Step 1 (`R313/A668`, CPU-only blind freeze, D-034, `$0.00` USD, blocked `LLAMASWAP_URL`, zero real-data reads of labels or predictions in Step 1, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (pure CPU `run`, seconds, results record) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-177 — MV-143: Stage-1 hybrid BGE-M3 + frozen D-161 9-head role-and-mark paragraph placement on Discovery CV and Public OOD-01 (2026-12-22, planner, supervised round 47; delegated, D-031; under D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176)

- **Found:** `MV-142` (`PR #1747`, `R313/A669`, independent D-023 clean-room audit `ready` `issuecomment-7941497193`, `215` rows / `1,302` checks / `0` mismatches) showed that under the frozen `D-161` scheme, **role-only** paragraph placement holds and transfers to the `MV-141`-cleared `MV-135` student (`placement_holds_and_transfers`: Discovery CV student soft `home_pair_acc = 0.6273 [0.5916, 0.6582]`, `intruder_auc = 0.6036 [0.5610, 0.6401]`; Public OOD-01 `0.6102 [0.5760, 0.6406]`, `0.6367 [0.5862, 0.6875]`), and student structure transfer is strong (`r = 0.94`–`0.99`). Two core Stage-1 `G-05` placement questions remain unmeasured under the frozen `D-161` scheme: (a) whether adding the `8` frozen `D-161` trained mark probabilities (`MV-135`/`MV-141`) improves role-only paragraph placement (`MV-142`), and (b) whether combining the `9`-head `D-161` move profile with stored `BGE-M3` sentence embeddings (`output/moves/mv92-r313/vectors.npz` `bge_m3_indep` for Discovery CV; `output/public-ood-rd04/ood_bge_vectors.npz` for Public OOD-01) beats `BGE-M3` alone on both Discovery 5-fold CV (`24` docs) and external Public OOD-01 (`40` docs).
- **Decided (pure CPU, `$0.00` USD, zero GPU/LLM/network calls, locked `test_half` completely untouched; before any mark or BGE-M3 placement figure is computed on `MV-135`/`MV-141`):**
  1. **New row `MV-143`** evaluates four arms on the exact `MV-142` Part B eligible multi-paragraph sections and planted cross-paragraph misplacement benchmark (`Discovery CV`: `24` docs, `191` eligible sections, verbatim `MV-84`/`MV-135` 5 folds; `Public OOD-01`: `40` docs, `181` eligible sections, `0` overlap with `29` `test_half`, `24` discovery, and `7` `MV-33` docs), using `2,000`-draw whole-document cluster bootstrap with deterministic seeds and zero test-set tuning:
     - **Arm A (`roles_only`):** exact `MV-142` student soft `9`-class role probability cosine paragraph-fit baseline (reproduces `MV-142` student soft).
     - **Arm B (`roles_plus_marks`):** student soft `9`-class role probabilities + `8` frozen `D-161` trained mark probabilities (`17`-dim unit-normalized feature vector, cosine paragraph-fit score, with `marks_only` `8`-dim descriptive contrast beside it).
     - **Arm C (`bge_only`):** unit-normalized `BGE-M3` `1,024`-dim cosine paragraph-fit score (`mv92-r313/vectors.npz` `bge_m3_indep` on Discovery CV; `public-ood-rd04/ood_bge_vectors.npz` on Public OOD-01, matched strictly by `doc::sec::p{p_idx}::s{in_p_idx}`), with document-centered `bge_centered` descriptive contrast beside it.
     - **Arm D (`hybrid_bge_plus_d161`):** zero-test-tuning weighted blend `(1 - w) * z(bge_only) + w * z(roles_plus_marks)` where standardization (`mean`, `std`) and a single scalar weight `w in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}` are selected strictly on Discovery training folds (maximizing mean of training-fold `home_pair_acc` and `intruder_auc`, tie-breaking toward smaller `w`), applied out-of-fold on each Discovery CV test fold and frozen-transferred (fitted on all `24` Discovery docs) to external Public OOD-01. Equal-weight `w = 0.5` and `bge_only + roles_only` stand beside as descriptive contrasts.
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures):**
     - `marks_over_roles_verdict`: `marks_improve_placement` (both Discovery CV and Public OOD-01 paired `Δ_home_pair_acc(roles_plus_marks - roles_only)` lower 95% CI `> 0.0` OR both `Δ_intruder_auc` lower 95% CI `> 0.0`, with neither harmed [upper CI `< 0.0`] on either split), `marks_harm_placement` (any primary metric upper 95% CI `< 0.0` on either split), or `no_clear_mark_gain` (otherwise).
     - `hybrid_over_bge_verdict`: `d161_improves_over_bge` (both Discovery CV and Public OOD-01 paired `Δ_home_pair_acc(hybrid - bge_only)` lower 95% CI `> 0.0` AND both `Δ_intruder_auc(hybrid - bge_only)` lower 95% CI `> 0.0`), `partial_hybrid_gain` (lower 95% CI `> 0.0` on at least one primary metric on both splits or on Discovery CV, with no primary metric harmed [upper CI `< 0.0`] on either split), `hybrid_harms_bge` (any primary metric upper 95% CI `< 0.0` on either split), or `no_gain_over_bge` (otherwise).
     - `bge_baseline_verdict`: `bge_strong_and_transfers` (`bge_only` `home_pair_acc` lower 95% CI `> 0.70` and `intruder_auc` lower 95% CI `> 0.70` on both splits), `bge_holds_and_transfers` (`> 0.55` on both splits), or `bge_not_shown` (otherwise).
  3. **Execution order:** Step 1 (`R313/A671`, CPU-only blind freeze, D-034, `$0.00` USD, blocked `LLAMASWAP_URL`, zero real-data reads of labels, predictions, or embedding values in Step 1, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (pure CPU `run`, seconds, results record) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-178 — MV-144: Stage-1 document-centered BGE-M3, MV-137 128-dim PCA preservation, and centered hybrid placement on Discovery CV and Public OOD-01 (2026-12-22, planner, supervised round 51; delegated, D-031; under D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177)

- **Found:** `MV-143` (`PR #1750`, `R313/A672`, independent D-023 clean-room audit `ready` `issuecomment-7945756368`, `961` checks + `4/4` digests + bitwise-exact clean-room recomputation, `0` mismatches) gave `marks_over_roles_verdict = no_clear_mark_gain`, `hybrid_over_bge_verdict = no_gain_over_bge` (missed Discovery CV `Δ_home_pair_acc` CI lo by `0.0008`: `+0.0055 [-0.0008, +0.0125]`, while Public OOD-01 gained `+0.0311 [+0.0166, +0.0450]`), and `bge_baseline_verdict = bge_holds_and_transfers`. Crucially, the descriptive `bge_centered` contrast in `MV-143` jumped sharply over raw `bge_only` on both Discovery CV (`home_pair_acc = 0.8288 [0.8018, 0.8518]` vs `0.7715`, `intruder_auc = 0.7580 [0.7150, 0.7887]` vs `0.7433`) and Public OOD-01 (`0.7007 [0.6760, 0.7250]` vs `0.5883`, `0.7063 [0.6538, 0.7601]` vs `0.6724`), while `MV-137` (`PR #1723`) identified `128` principal components of document-centered `BGE-M3` as the candidate `EX-01` exemplar representation (`1/8`th the storage).
- **Decided (pure CPU, `$0.00` USD, zero GPU/LLM/network calls, locked `test_half` completely untouched; before any paired centering, PCA-128 placement, or centered-hybrid figure is computed):**
  1. **New row `MV-144`** evaluates four primary arms on the exact `MV-142`/`MV-143` Part B teacher-agreed eligible multi-paragraph benchmark (`Discovery CV`: `24` docs, `191` eligible sections, `22,008` home pairs, `3,157` sentences, verbatim `MV-84`/`MV-135` 5 folds; `Public OOD-01`: `40` docs, `181` eligible sections, `3,381` home pairs, `1,657` sentences; `0` overlap with `29` `test_half`, `24` discovery, and `7` `MV-33` docs), using `2,000`-draw whole-document cluster bootstrap with deterministic seeds and zero test-set tuning:
     - **Arm A (`bge_only`):** unit-normalized raw `BGE-M3` `1,024`-dim cosine paragraph-fit baseline (reproduces `MV-143` Arm C).
     - **Arm B (`bge_centered`):** document-mean-centered `BGE-M3` `1,024`-dim unit-normalized cosine paragraph-fit score (document mean computed over all sentences of that document in the split, subtracted per sentence, then L2-normalized; reproduces `MV-143` descriptive `bge_centered`).
     - **Arm C (`bge_centered_pca128`):** `MV-137`-style `128`-dim PCA projection of document-centered `BGE-M3` (`PCA` axes fitted strictly on Discovery training folds' document-centered `BGE-M3` vectors — zero test-fold leakage; applied out-of-fold on Discovery CV test folds, and fitted on all `24` Discovery docs then frozen-transferred to external Public OOD-01; projected `128`-dim vectors L2-normalized for cosine paragraph-fit). Descriptive `pca64` and `pca256` contrasts stand beside it.
     - **Arm D (`hybrid_centered_plus_d161`):** zero-test-tuning weighted blend `(1 - w) * z(bge_centered) + w * z(roles_plus_marks)` where standardization (`mean`, `std`) and scalar `w in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}` are selected strictly on Discovery training folds (maximizing mean of training-fold `home_pair_acc` and `intruder_auc`, tie-breaking toward smaller `w`), applied out-of-fold on Discovery CV and frozen-transferred (fitted on all `24` Discovery docs) to external Public OOD-01. Descriptive `hybrid_pca128_plus_d161` and `hybrid_centered_plus_roles` stand beside it.
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures):**
     - `centered_over_raw_verdict`: `centering_improves_placement` (both Discovery CV and Public OOD-01 paired `Δ_home_pair_acc(bge_centered - bge_only)` lower 95% CI `> 0.0` AND neither split's `Δ_intruder_auc` upper 95% CI `< 0.0`), `centering_harms_placement` (any primary metric upper 95% CI `< 0.0` on either split), or `no_clear_centering_gain` (otherwise).
     - `pca128_preservation_verdict`: `pca128_preserves_centered` (both Discovery CV and Public OOD-01 paired `Δ_home_pair_acc(bge_centered_pca128 - bge_centered)` lower 95% CI `>= -0.015` AND both `Δ_intruder_auc(bge_centered_pca128 - bge_centered)` lower 95% CI `>= -0.015`), `pca128_loses_placement` (any primary metric upper 95% CI `< -0.015` on either split), or `pca128_inconclusive` (otherwise).
     - `hybrid_over_centered_verdict`: `d161_improves_over_centered` (both Discovery CV and Public OOD-01 paired `Δ_home_pair_acc(hybrid_centered_plus_d161 - bge_centered)` lower 95% CI `> 0.0` AND both `Δ_intruder_auc` lower 95% CI `> 0.0`), `partial_hybrid_gain` (lower 95% CI `> 0.0` on at least one primary metric on both splits or on Discovery CV, with no primary metric harmed [upper CI `< 0.0`] on either split), `hybrid_harms_centered` (any primary metric upper 95% CI `< 0.0` on either split), or `no_gain_over_centered` (otherwise).
  3. **Execution order:** Step 1 (`R313/A674`, CPU-only blind freeze, D-034, `$0.00` USD, blocked `LLAMASWAP_URL`, zero real-data reads of labels, predictions, or embedding values in Step 1, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (pure CPU `run`, seconds, results record) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-179 — MV-145: Stage-1 operational G-05 cross-paragraph misplacement flagging and two-layer funnel recall on Discovery CV and Public OOD-01 (2026-12-22, planner, supervised round 55; delegated, D-031; under D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177, D-178)

- **Found:** `MV-144` (`PR #1753`, `R313/A675`, independent D-023 clean-room audit `ready` `issuecomment-7948533047`, `1,329` leaf values bitwise-exact clean-room recomputation + `1,228` markdown/PR checks + `3/3` SHA-256 digests, `0` mismatches) gave `centered_over_raw_verdict = centering_improves_placement` (`bge_centered` vs `bge_only` `Δ_home_pair_acc = +0.0573 [+0.0449, +0.0699]` Discovery CV, `+0.1124 [+0.0880, +0.1338]` Public OOD-01; `Δ_intruder_auc = +0.0109 [-0.0098, +0.0409]` Discovery CV, `+0.0468 [+0.0126, +0.0845]` Public OOD-01), `pca128_preservation_verdict = pca128_inconclusive` (descriptive `pca256` recovers `0.8247` vs `0.8288` Discovery and `0.6980` vs `0.7007` Public OOD-01), and `hybrid_over_centered_verdict = partial_hybrid_gain` (Discovery CV `Δ_intruder_auc = +0.0093 [+0.0015, +0.0251]`, no metric harmed). However, `MV-142`–`MV-144` measured ranking metrics (`home_pair_acc`, `intruder_auc`), NOT the operational `G-05` gate bars in `architecture.md` §6 (`Precision >= 0.70 @ Recall >= 0.50` and `<= 1.0` false flag per unperturbed document `FF/doc <= 1.0`), nor whether a fast `bge_centered + D-161` Stage-1 funnel achieves sufficient recall at `<= 20%` candidate budget on both Discovery CV (`24` docs) and external Public OOD-01 (`40` docs).
- **Decided (pure CPU, `$0.00` USD, zero GPU/LLM/network calls, locked `test_half` completely untouched; before any operational flagging or funnel figure is computed on `MV-134`/`MV-135`/`MV-141`):**
  1. **New row `MV-145`** constructs a deterministic operational cross-paragraph misplacement denominator on the exact `MV-142`–`MV-144` Part B teacher-agreed eligible multi-paragraph sections (`Discovery CV`: `24` docs, `191` eligible sections, `3,157` eligible sentences, verbatim `MV-84`/`MV-135` 5 folds; `Public OOD-01`: `40` docs, `181` eligible sections, `1,657` eligible sentences; `0` overlap with `29` `test_half`, `24` discovery, and `7` `MV-33` docs):
     - **Operational denominator:** in each eligible multi-paragraph section, `1` deterministically planted cross-paragraph relocation (using the exact `MV-142`/`MV-144` intruder draw: source sentence moved into a foreign target paragraph of the same section, scored in its foreign paragraph) forms the **positive** class (`n_pos = 191` Discovery CV, `181` Public OOD-01), while all unperturbed eligible sentences in those sections (excluding the removed source sentence's planted copy, scored in their true home paragraphs with LOO centroids) form the **negative** class (`n_neg = 2,966` Discovery CV, `1,476` Public OOD-01; total `3,157` Discovery CV, `1,657` Public OOD-01).
     - **Four primary fast arms (all zero-test-tuning, fitted strictly on Discovery training folds and frozen-transferred from all `24` Discovery docs to Public OOD-01):**
       - **Arm A (`bge_only_margin`):** raw `BGE-M3` `1,024`-dim LOO margin `max_{q != own} cos(s, mu_q) - cos(s, mu_{own \ {s}})`.
       - **Arm B (`bge_centered_margin`):** document-mean-centered `BGE-M3` `1,024`-dim LOO margin.
       - **Arm C (`d161_margin`):** frozen `D-161` `9`-head (`roles_plus_marks`, `17`-dim unit-normalized) LOO margin.
       - **Arm D (`fast_oof_logistic`):** strictly out-of-fold L2-regularized logistic regression (`C in {0.1, 1.0, 10.0}` selected on Discovery training folds maximizing training-fold `PR-AUC`, tie-breaking toward smaller `C`, features standardized on training folds only; fitted on all `24` Discovery docs for frozen transfer to Public OOD-01) over `5` purely fast features: (1) `bge_centered_margin`, (2) `bge_centered_own_sim`, (3) `bge_centered_margin_sec_z` (within-section z-scored margin), (4) `d161_margin`, (5) `d161_own_sim`.
     - **Descriptive contrasts beside (deciding nothing):** `bge_centered_pca256_margin` (training-fold-only `256`-dim PCA), `bge_centered_pca128_margin`, and `bge_centered_margin_sec_z`.
     - **Metrics (`2,000`-draw whole-document cluster bootstrap, deterministic seeds):** `PR-AUC`, `ROC-AUC`, `funnel_recall_at_20pct` (recall of planted positives in the top `20%` of scored sentences per split, plus `funnel_recall_at_15pct` descriptive), and OOF-calibrated operating points (`P@R50`, `R@R50`, `FF/doc@R50`, `P@1FF`, `R@1FF`, `FF/doc@1FF` using thresholds `tau_r50` and `tau_1ff` calibrated strictly on Discovery training folds, with split-level oracle `FF/doc@R50_oracle` and `R@1FF_oracle` reported beside as descriptive upper bounds).
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures):**
     - `centered_margin_verdict`: `centering_improves_flagging` (both Discovery CV and Public OOD-01 paired `Δ_PR_AUC(bge_centered_margin - bge_only_margin)` lower 95% CI `> 0.0` AND neither split's `Δ_funnel_recall_at_20pct` upper 95% CI `< 0.0`), `centering_harms_flagging` (any primary metric upper 95% CI `< 0.0` on either split), or `no_clear_centering_flagging_gain` (otherwise).
     - `fast_oof_over_centered_verdict`: `fast_oof_improves_flagging` (both Discovery CV and Public OOD-01 paired `Δ_PR_AUC(fast_oof_logistic - bge_centered_margin)` lower 95% CI `> 0.0` AND neither split's `Δ_funnel_recall_at_20pct` upper 95% CI `< 0.0`), `partial_fast_oof_gain` (lower 95% CI `> 0.0` on `Δ_PR_AUC` on at least one split with no primary metric harmed [upper CI `< 0.0`] on either split), `fast_oof_harms_flagging` (any primary metric upper 95% CI `< 0.0` on either split), or `no_gain_over_centered_margin` (otherwise).
     - `fast_operational_bar_verdict`: `fast_clears_g05_bar` (`fast_oof_logistic` clears OOF-calibrated `P@R50 >= 0.70`, `R@R50 >= 0.50`, and `FF/doc@R50 <= 1.0` on BOTH Discovery CV and Public OOD-01), `fast_funnel_ready_needs_slow_verifier` (does not clear `fast_clears_g05_bar`, AND `fast_oof_logistic` `funnel_recall_at_20pct` lower 95% CI `>= 0.70` on BOTH Discovery CV and Public OOD-01), or `fast_insufficient_for_funnel` (otherwise).
  3. **Execution order:** Step 1 (`R313/A677`, CPU-only blind freeze, D-034, `$0.00` USD, blocked `LLAMASWAP_URL`, zero real-data reads of labels, predictions, or embedding values in Step 1, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (pure CPU `run`, seconds, results record) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-180 — MV-146: Stage-1 slow-layer local-LLM cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01 (2026-12-22, planner, supervised round 59; delegated, D-031; under D-034, D-023, D-039, D-050, D-069, D-089, D-102, D-161, D-176, D-179)

- **Found:** Audited `MV-145` (`PR #1756`, merge `67f1cca5`) established that document-mean centering (`centering_improves_flagging`) and the strictly OOF 5-feature fast logistic combiner (`fast_oof_improves_flagging`) both improve cross-paragraph misplacement flagging, yet even the best fast-layer combiner reads **`fast_insufficient_for_funnel`** (Discovery CV `P@R50 = 0.2535`, `FF/doc@R50 = 11.0417`, `funnel_recall_at_20pct = 0.6492` [CI lo `0.5869 < 0.70`]; Public OOD-01 `P@R50 = 0.3745`, `FF/doc@R50 = 3.6750`, `funnel_recall_at_20pct = 0.5525` [CI lo `0.4581 < 0.70`]). In `docs/todo-01-experiments.md` (`G-05`), the explicit fallback when the fast layer fails `precision >= 0.70 @ recall >= 0.50` and `<= 1.0` false flag per good report is the **slow layer** (`architecture.md` §1 & §6: local LLM reviewing a section). The slow layer has never been evaluated on operational cross-paragraph misplacement flagging or on clean unperturbed sections (`FF/doc`).
- **Decided (Public OOD-01 only, `$0.00` USD, local `c0.qwen3.8-27b-hq` and `c2.gemma-26b` via `gq` with D-089 unloads, locked `test_half` and private discovery docs completely untouched; before any slow-layer reader runs):**
  1. **New row `MV-146`** evaluates the Stage-1 slow layer on the exact `40` Public OOD-01 documents and `181` `MV-142`–`MV-145` Part B teacher-agreed eligible multi-paragraph sections (`506` eligible paragraphs, `1,657` eligible sentences; `0` overlap with `29` `test_half`, `24` discovery, and `7` `MV-33` docs):
     - **Paired blind section benchmark (`362` main items, never paired in the same prompt, randomized deterministic order, neutral prompt not revealing whether any sentence is misplaced):**
       - **Perturbed items (`n = 181`):** exact `MV-142`–`MV-145` deterministic source sentence relocated into its deterministic foreign target paragraph in the same section, inserted at a deterministic seeded slot across `[0, ..., len(target_para)]` (so position alone cannot be exploited; exact slot recorded in `freeze.json`).
       - **Clean unperturbed controls (`n = 181`):** the exact same sections with `0` relocations, measuring clean-report false flags (`FF_clean_per_doc`) honestly without forcing a flag.
     - **Validity & repeatability controls (per reader, exact `MV-131` discipline):** `16` code-authored synthetic multi-paragraph mini-sections (`8` clean + `8` clearly perturbed, zero corpus text) and `30` deterministic repeat items (`15` perturbed + `15` clean from the `362` main items) run independently a second time (`408` total calls per reader).
     - **Canonical local readers & strict JSON schema:** `c0.qwen3.8-27b-hq` (on `c0`) and `c2.gemma-26b` (on `c2`), strict JSON-only output `{"has_misplaced": bool, "sentence_id": "S#"|null, "suggested_paragraph": "P#"|null, "confidence": "high"|"medium"|"low"}` (refusing unknown IDs, extra keys, `suggested_paragraph == current_paragraph`, or inconsistent fields; at most `1` retry on parse failure).
     - **Three primary arms (`2,000`-draw whole-document cluster bootstrap over the `40` Public OOD-01 docs, deterministic seeds):** `qwen_slow`, `gemma_slow`, and `two_reader_consensus` (flags only when both readers flag the exact same `sentence_id`). **Descriptive beside (deciding nothing):** `high_confidence_only` per reader, `two_reader_union`, `target_paragraph_exact_match` (`R_exact_and_home`), insertion-slot breakdown (`start`/`middle`/`end`), and side-by-side comparison with audited `MV-145` `fast_oof_logistic` on the same `40` docs.
     - **Operational metrics:** exact-sentence recall on perturbed sections (`R_exact = TP / 181`), operational precision (`P_op = TP / (TP + FP_clean + FP_wrong_sent_in_perturbed)`), clean-report false flags per document (`FF_clean_per_doc = FP_clean / 40`), and total false flags per document (`FF_total_per_doc`).
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures):**
     - `reader_validity_verdict`: `both_readers_valid` (both readers clear synthetic parsed `>= 15/16`, synthetic accuracy `>= 0.85`, main parsed `>= 0.95`, repeat parsed `>= 29/30`, repeat decision agreement `>= 0.85`), `one_reader_valid` (exactly one clears all `5` bars), or `neither_reader_valid` (neither clears).
     - `slow_operational_bar_verdict` (evaluated across valid arms only; `not_measured` if `neither_reader_valid`): `slow_clears_g05_bar` (at least one valid arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean_per_doc <= 1.0` on Public OOD-01), `slow_partial_signal` (does not clear `slow_clears_g05_bar`, AND at least one valid arm achieves `R_exact` lower 95% CI `> 0.30` AND `P_op` lower 95% CI `> 0.50`), or `slow_insufficient_for_g05` (otherwise).
  3. **Execution order:** Step 1 (`R313/A680`, CPU-only blind freeze, D-034, `$0.00` USD, blocked `LLAMASWAP_URL`, zero real-text LLM calls, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (parallel `c0.qwen3.8-27b-hq` + `c2.gemma-26b` under `gq` with D-089 unloads, stocking both `c0` and `c2` per D-102, then CPU `score` and results record) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, public text only, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-181 — MV-147: Stage-1 two-layer (`MV-145` fast-propose + local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01 (2026-12-22, planner, supervised round 65; delegated, D-031; under D-034, D-023, D-039, D-050, D-069, D-089, D-102, D-161, D-176, D-179, D-180)

- **Found:** Audited `MV-145` (`PR #1756`, merge `67f1cca5`) showed the fast layer alone (`fast_oof_logistic`, `5` fast features) misses `G-05`'s operational bar (`Public OOD-01` `P@R50 = 0.3745`, `FF/doc@R50 = 3.6750`, `funnel@20% = 0.5525` [CI lo `0.4581 < 0.70`]). Audited `MV-146` (`PR #1759`, merge `310c5b16`) then showed that asking local slow-layer readers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`) to **blindly scan an entire multi-paragraph section** without a candidate fails both synthetic validity (`qwen` `11/16 = 0.6875`, `gemma` `13/16 = 0.8125`, `reader_validity_verdict = neither_reader_valid`, `slow_operational_bar_verdict = not_measured`) and recall (`qwen_slow`: `TP = 27`, `FP = 0`, `P_op = 1.0000`, `R_exact = 0.1492`; `gemma_slow`: `TP = 29`, `FP = 62`, `P_op = 0.3187`, `R_exact = 0.1602`). Neither standalone layer clears `G-05`, leaving the exact **two-layer** design of `architecture.md` §1 & §6 (fast layer proposes candidate sentences; slow layer verifies each highlighted candidate in its section context) untested.
- **Decided (Public OOD-01 only, `$0.00` USD, local `c0.qwen3.8-27b-hq` and `c2.gemma-26b` via `gq` with D-089 unloads, zero retraining, locked `test_half` and private discovery docs completely untouched; before any Step 2 verifier runs):**
  1. **New row `MV-147`** evaluates **two-layer candidate verification** on the exact `40` Public OOD-01 documents and `181` perturbed + `181` clean multi-paragraph sections frozen in `MV-146` (`output/moves/mv146-r313/freeze.json` pinned by SHA-256 `36675580…`; `0` overlap with `29` `test_half`, `24`/`33` discovery, and `7` `MV-33` docs):
     - **Frozen fast-layer proposer (zero retraining, zero private discovery reads):** applies the audited, frozen `fast_oof_logistic_frozen_transfer_fit` (`mean`, `std`, L2 logistic weights/intercept) pinned by SHA-256 from `output/moves/mv145-r313/results.json` (`9b999b8b…`) to the pinned Public OOD-01 `BGE-M3` cache and `MV-141` `ModernBERT-large` student predictions to score every Part B eligible sentence in each of the `181` perturbed and `181` clean sections, selecting the deterministic **top-2 highest-scoring candidates per section** (`rank = 1` and `rank = 2`; tie-breaking deterministically by `(score desc, sentence_index asc)`).
     - **Focused blind candidate-verification prompt (`724` main items = `362` perturbed candidates + `362` clean candidates, randomized deterministic order, one highlighted candidate sentence `S*` per call, blind to perturbed/clean status and fast rank):** asks whether the highlighted sentence `S*` (currently in paragraph `P_curr`) fits its current paragraph or is misplaced and belongs in another paragraph `P_suggested` of the section, with strict JSON-only output `{"is_misplaced": bool, "suggested_paragraph": "P#"|null, "confidence": "high"|"medium"|"low"}` (refusing unknown IDs, extra keys, `suggested_paragraph == current_paragraph`, or inconsistent fields; at most `1` retry on parse failure).
     - **Validity & repeatability controls (per reader, exact `MV-131`/`MV-146` discipline):** `16` code-authored synthetic candidate-verification mini-sections (`8` clean-candidate + `8` misplaced-candidate, zero corpus text, candidate sentence explicitly highlighted) and `30` deterministic repeat items (`15` perturbed-section candidates + `15` clean-section candidates from the `724` main items) run independently a second time (`770` total calls per reader, `~25–33 min` in parallel on `c0` and `c2`).
     - **Six primary arms (`2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 docs, deterministic seeds):** `qwen_top1`, `gemma_top1`, `consensus_top1` (evaluating rank-1 fast candidate per section only), and `qwen_top2`, `gemma_top2`, `consensus_top2` (evaluating top-2 fast candidates per section; if a reader flags both candidates in a section, it selects the higher-confidence flag, tie-breaking to `rank = 1`, so each section produces at most `1` flag — directly comparable to `MV-146`). **Descriptive beside (deciding nothing):** fast-proposer candidate ceiling (`top1_recall_ceiling`, `top2_recall_ceiling` on the `181` perturbed sections), per-candidate conditional precision/recall given the true intruder was proposed, `high_confidence_only` per reader, `union_top1`/`union_top2`, `R_exact_and_home`, and insertion-slot (`start`/`middle`/`end`) breakdown.
     - **Operational metrics (exact `MV-146` definitions):** `R_exact = TP / 181`, `P_op = TP / (TP + FP_clean + FP_wrong_sent_in_perturbed)`, `FF_clean_per_doc = FP_clean / 40`, and `FF_total_per_doc`.
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures):**
     - `verifier_validity_verdict`: `both_verifiers_valid` (both readers clear synthetic parsed `>= 15/16`, synthetic accuracy `>= 0.85`, main parsed `>= 0.95`, repeat parsed `>= 29/30`, repeat decision agreement `>= 0.85`), `one_verifier_valid` (exactly one clears all `5` bars), or `neither_verifier_valid` (neither clears).
     - `two_layer_operational_bar_verdict` (evaluated across valid primary arms only; `not_measured` if `neither_verifier_valid`): `two_layer_clears_g05_bar` (at least one valid primary arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean_per_doc <= 1.0` on Public OOD-01), `two_layer_partial_signal` (does not clear `two_layer_clears_g05_bar`, AND at least one valid primary arm achieves `R_exact` lower 95% CI `> 0.30` AND `P_op` lower 95% CI `> 0.50`), or `two_layer_insufficient_for_g05` (otherwise).
  3. **Execution order:** Step 1 (`R313/A682`, CPU-only blind freeze, D-034, `$0.00` USD, blocked `LLAMASWAP_URL`, zero real-text LLM calls, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (parallel `c0.qwen3.8-27b-hq` + `c2.gemma-26b` under `gq` with D-089 unloads, stocking both `c0` and `c2` per D-102, then CPU `score` and results record) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, public text only, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-182 — MV-148: Stage-1 fast-layer local-neighbor coherence + paragraph-centroid cross-paragraph misplacement flagging and two-layer proposer ceiling on Discovery CV and Public OOD-01 (2026-12-22, planner, supervised round 71; delegated, D-031; under D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, D-177, D-178, D-179, D-180, D-181)

- **Found:** Audited `MV-147` (`PR #1762`, merge `1d31d24a`) resolved `MV-146`'s whole-section scanning validity failure (`verifier_validity_verdict = both_verifiers_valid`, `5/5` bars at `100%` for both `c0.qwen3.8-27b-hq` and `c2.gemma-26b`) and cleared `G-05`'s precision and clean-section false-flag bars with wide headroom (`qwen_top2`: `P_op = 0.8077 [0.7000, 0.9216]`, `FF_clean/doc = 0.0750 [0.0000, 0.1750]`), but returned `two_layer_operational_bar_verdict = two_layer_insufficient_for_g05` (`qwen_top2` `R_exact = 0.2320 [0.1667, 0.2971]`). Diagnostics isolated two multiplicative recall bottlenecks: (1) the frozen `MV-145` fast proposer (`5` bag-of-sentences paragraph-centroid features, zero local-neighbor coherence features) surfaces only `73/181` (`0.4033`) true intruders in top-1 and `99/181` (`0.5470`) in top-2, capping any top-2 verifier well below `R_exact >= 0.50`; and (2) conditional on a true intruder being proposed, `qwen` flagged `43/99` (`0.4343`) with `100%` of flags emitted as `confidence="high"` under a binary prompt. Upgrading the fast proposer comes first (pure CPU, `$0.00` USD) before spending GPU time on calibrated/graded slow verification.
- **Decided (pure CPU, `$0.00` USD, zero GPU/LLM/network calls, zero neural retraining, locked `test_half` completely untouched; before any Step 2 run):**
  1. **New row `MV-148`** evaluates whether adding **`5` local-neighbor coherence features** (computed purely from the pinned document-centered `BGE-M3` embeddings and `MV-135`/`MV-141` `D-161` predictions, zero new embeddings) to `MV-145`'s `5` paragraph-centroid features (`10` features total, trained via the exact `MV-145` `5`-fold OOF L2 logistic regression `C in {0.1, 1.0, 10.0}` on Discovery CV `24` docs and transferred frozen to Public OOD-01 `40` docs) improves operational `G-05` flagging and two-layer proposer recall ceilings:
     - **Five local-neighbor coherence features (in perturbed section order, deterministic boundary handling):**
       1. `local_neighbor_sim`: mean cosine similarity of document-centered `BGE-M3` `s_i` to its immediate same-paragraph neighbors (`s_{i-1}` and/or `s_{i+1}`; single neighbor at paragraph start/end; `0.0` if singleton).
       2. `local_neighbor_sim_sec_z`: within-section z-score of `local_neighbor_sim` (`0.0` if section std `< 1e-12`).
       3. `local_bridge_drop`: for interior sentences (`has_left` and `has_right`), `cos(s_{i-1}, s_{i+1}) - mean(cos(s_i, s_{i-1}), cos(s_i, s_{i+1}))`; `0.0` at paragraph boundaries.
       4. `local_best_other_neighbor_margin`: `max_{p != curr} max_{u in p} cos(s_i, u) - local_neighbor_sim`.
       5. `d161_neighbor_sim`: mean cosine similarity of `s_i`'s `D-161` `9`-head role+mark vector to its immediate same-paragraph neighbors.
     - **Exact paired comparison against `MV-145` `fast_oof_logistic` (`2,000`-draw whole-document cluster bootstrap):**
       - Operational `G-05` metrics on Discovery CV (`24` docs) and Public OOD-01 (`40` docs): `PR-AUC`, `P@R50`, `R@R50`, `FF/doc@R50`, `funnel_recall_at_20pct`, and paired deltas `(fast_local_coherence_logistic - mv145_fast_oof_logistic)` on `PR-AUC` and `funnel_recall_at_20pct`.
       - Two-layer proposer recall ceilings on the exact `181` Public OOD-01 perturbed sections pinned in `MV-146`/`MV-147` (`freeze.json` `sha256: 36675580…`): `top1_recall_ceiling`, `top2_recall_ceiling`, `top3_recall_ceiling`, `top4_recall_ceiling`, and paired delta `(fast_local_coherence_logistic - mv145_fast_oof_logistic)` on `top2_recall_ceiling`.
       - **Descriptive beside (deciding nothing):** `local_coherence_only` (`5`-feature) ablation, standardized logistic weights, `slot_bucket` (`start`/`middle`/`end`) breakdown of `top2_recall_ceiling`, and `funnel_recall_at_15pct`.
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures):**
     - `local_coherence_over_mv145_verdict`: `local_coherence_improves_proposer` (paired `Δ_pr_auc` CI lo `> 0.0` on BOTH Discovery CV and Public OOD-01, AND paired Public OOD-01 `Δ_top2_recall_ceiling` CI lo `> 0.0`, AND no primary metric `ci_hi < 0.0` on either split), `partial_local_coherence_gain` (not `local_coherence_improves_proposer`, AND at least one of Discovery CV `Δ_pr_auc`, Public OOD-01 `Δ_pr_auc`, or Public OOD-01 `Δ_top2_recall_ceiling` has CI lo `> 0.0`, AND no primary metric `ci_hi < 0.0` on either split), `local_coherence_harms_proposer` (any primary paired delta `ci_hi < 0.0` on either split), or `no_gain_over_mv145` (otherwise).
     - `proposer_operational_bar_verdict`: `fast_clears_g05_bar` (`fast_local_coherence_logistic` clears OOF-calibrated `P@R50 >= 0.70`, `R@R50 >= 0.50`, AND `FF/doc@R50 <= 1.0` on BOTH Discovery CV and Public OOD-01), `proposer_ready_for_graded_verifier` (not `fast_clears_g05_bar`, AND Public OOD-01 `top2_recall_ceiling` CI lo `>= 0.70` OR `funnel_recall_at_20pct` CI lo `>= 0.70` on BOTH Discovery CV and Public OOD-01), or `proposer_still_insufficient` (otherwise).
  3. **Execution order:** Step 1 (`R313/A686`, CPU-only blind freeze, D-034, `$0.00` USD, blocked sockets, zero real-data value reads, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (pure-CPU `run` & results record) → independent D-023 clean-room audit. If `proposer_ready_for_graded_verifier`, follow with `MV-149` (graded `0–10` slow verification on `c0`/`c2`). No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-183 — MV-149: Stage-1 two-layer (`MV-148` top-4 fast-propose + graded `0–10` local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01 (2026-12-22, planner, supervised round 76; delegated, D-031; under D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180, D-181, D-182)

- **Found:** Audited `MV-148` (`PR #1765`, merge `0dff9f9e`) returned `local_coherence_over_mv145_verdict = partial_local_coherence_gain` (Discovery CV `Δ_pr_auc = +0.0767 [+0.0353, +0.1180]`; Public OOD-01 `Δ_pr_auc = -0.0119`, `Δ_top2_recall_ceiling = +0.0110` to `97/181 = 53.59%`) and `proposer_operational_bar_verdict = proposer_still_insufficient`. Pure embedding + `D-161` linear features plateau around `53.6%` at top-2, **but** descriptively `fast_local_coherence_logistic` reaches **`top3_recall_ceiling = 125/181 = 69.06% [61.75%, 75.71%]`** and **`top4_recall_ceiling = 147/181 = 81.22% [74.21%, 87.85%]`** (95% CI lo `> 0.70`) on the exact `181` Public OOD-01 perturbed sections. Meanwhile, audited `MV-147` (`PR #1762`) showed that focused single-candidate verification passes `5/5` validity bars at `100%` for both `c0.qwen3.8-27b-hq` and `c2.gemma-26b` and clears `G-05` precision (`0.8077`) and clean-section false-flag (`0.0750`) bars, with conditional recall limited (`43.4%`) by a binary prompt that emitted `100%` `confidence="high"`. Expanding the fast proposal budget to **top-4** (`81.22%` recall ceiling) and replacing the binary prompt with a **graded `0–10` misplacement score** + **section-level `argmax` selection** directly targets both bottlenecks on free local GPUs (`c0` and `c2` in parallel per D-102).
- **Decided (Public OOD-01 only, `$0.00` USD, local `c0.qwen3.8-27b-hq` and `c2.gemma-26b` via `gq` with D-089 unloads, zero neural retraining, locked `test_half` and private discovery docs completely untouched; before any Step 2 run):**
  1. **New row `MV-149`** evaluates the two-layer pipeline on the exact `181` Public OOD-01 perturbed sections and `181` matched clean sections pinned in `MV-146`/`MV-147`:
     - **Fast proposer:** frozen `MV-148` `fast_local_coherence_logistic` (`10` features, all-24-doc discovery fit from audited `output/moves/mv148-r313/results.json`), proposing `k = min(4, n_eligible_sentences)` candidates per section (deterministic ascending `sentence_index` tie-break).
     - **Graded `0–10` slow verifier:** both `c0.qwen3.8-27b-hq` and `c2.gemma-26b` (`temperature = 0`, `max_tokens = 1024`, `attempts = 2`, `timeout = 180 s`) score each highlighted candidate sentence in full section context with strict JSON `{"misplacement_score": <int 0..10>, "target_paragraph": <int or null>, "reason": "<short>"}` (`0-2 = clearly fits`, `3-5 = somewhat awkward/ambiguous but acceptable`, `6-8 = likely belongs in another paragraph`, `9-10 = clearly misplaced intruder`). Each reader also runs `30` deterministic repeat candidates (seed `149003`) and the exact `16` `MV-147` synthetic control items (`score >= 6` = misplaced).
     - **Primary operational arms (`2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 docs):** section-level `argmax` selection (`qwen_top4_argmax`, `gemma_top4_argmax`, and `mean_top4_argmax` averaging both valid readers' `0..10` scores; flag the single highest-scoring candidate in a section, tie-broken by fast-proposer rank, iff `score >= tau`) at (a) preregistered fixed rubric cutoff `score >= 6` and (b) nested 5-fold doc-level OOF-calibrated `tau_oof` (`tau in {0.0, 0.5, ..., 10.0}` maximizing training-fold `R_exact` subject to `P_op >= 0.70` and `FF_clean/doc <= 1.0`, evaluated strictly out-of-fold). Also report threshold-free `PR-AUC`, `ROC-AUC`, and paired whole-document cluster bootstrap `Δ_R_exact` against audited `MV-147` `qwen_top2` (`0.2320`).
     - **Descriptive beside (deciding nothing):** fixed cutoffs `>= 5`, `>= 7`, `>= 8`; multi-flagging without section-argmax; `top2`/`top3` subsets of the same `top4` reads; score histograms (`0..10`); target-paragraph accuracy; `slot_bucket` (`start`/`middle`/`end`) breakdown.
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures):**
     - `verifier_validity_verdict` (`5` bars per reader: `parse_rate >= 0.98` with integer `0..10`, `synthetic_accuracy >= 0.85` at `score >= 6`, `repeat_answered_twice >= 0.90`, `repeat_agreement` binary `>= 0.85` at `score >= 6` AND `|Δ_score| <= 2` on `>= 0.85` of repeats, `zero_unmapped_ids = 100%`): `both_verifiers_valid`, `one_verifier_valid`, or `neither_verifier_valid`.
     - `two_layer_graded_operational_verdict` (valid verifiers only): `not_measured` (if `neither_verifier_valid`), `graded_two_layer_clears_g05_bar` (any valid primary arm at `score >= 6` or `tau_oof` clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean/doc <= 1.0`), `graded_two_layer_improves_over_mv147` (not `clears`, AND any valid primary arm has `P_op >= 0.70`, `FF_clean/doc <= 1.0`, `R_exact >= 0.35`, AND paired `Δ_R_exact` over `MV-147` `qwen_top2` has CI lo `> 0.0`), or `graded_two_layer_insufficient_for_g05` (otherwise).
  3. **Execution order:** Step 1 (`R313/A689`, CPU-only blind freeze, D-034, `$0.00` USD, blocked sockets, zero real-text LLM calls, zero label/ceiling peeking, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (parallel `c0.qwen3.8-27b-hq` + `c2.gemma-26b` under `gq` with D-089 unloads, stocking both `c0` and `c2` per D-102, CPU `score` & results record) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-184 — MV-150: Stage-1 two-layer (`MV-148` top-4 fast-propose + listwise comparative local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01 (2026-12-22, planner, supervised round 85; delegated, D-031; under D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183)

- **Found:** Audited `MV-149` (`PR #1769`, merge `1e109ad7`, independent D-023 clean-room audit `ready` `issuecomment-7967704905`, `0` blocking / `0` material / `0` nit, `1,679/1,679` JSON leaves & `952/952` markdown values bitwise-exact) established `verifier_validity_verdict = both_verifiers_valid` (`5/5` bars for both `c0.qwen3.8-27b-hq` and `c2.gemma-26b`) and `two_layer_graded_operational_verdict = graded_two_layer_insufficient_for_g05` (`qwen_top4_argmax_fixed_ge6`: `P_op = 0.8065`, `FF_clean/doc = 0.0750`, `R_exact = 0.2762 [0.2043, 0.3543]`, `PR-AUC = 0.6149`, `ROC-AUC = 0.7891`, `Δ_R_exact vs MV-147 = +0.0442 [-0.0166, 0.1029]`; `gemma_top4_argmax_fixed_ge6`: `R_exact = 0.3591`, `P_op = 0.3963`, `FF_clean/doc = 1.2750`; `mean_top4_argmax_tau_oof`: `PR-AUC = 0.6371`, `ROC-AUC = 0.8099`, `P_op = 0.7966`, `R_exact = 0.2597`). Critically, `MV-149` §3.4 showed that even with a `0–10` rubric and `81.22%` (`147/181`) top-4 proposer recall ceiling, evaluating each candidate **in isolation** left `qwen` strictly bimodal (`90` true intruders scored `0`, `1` scored `1`, `0` scored `2..6`, `53` scored `7..10`) and required `1,494` calls/reader (`1h 13m` on `c0`). Comparing all `4` fast-proposed candidates **side-by-side in a single listwise call per section** (while still permitting abstention on clean sections) directly tests whether within-section comparative contrast recovers the missed recall at `4x` lower latency (`408` calls/reader: `~20 min` on `c0`, `~7 min` on `c2`), and serves as the terminal Stage-1 cross-paragraph local-LLM verifier architecture test on Public OOD-01.
- **Decided (Public OOD-01 only, `$0.00` USD, local `c0.qwen3.8-27b-hq` and `c2.gemma-26b` via `gq` with D-089 unloads, zero neural retraining, locked `test_half` and private discovery docs completely untouched; before any Step 2 run):**
  1. **New row `MV-150`** evaluates **listwise comparative top-4 slow verification** on the exact `40` Public OOD-01 docs and `181` perturbed + `181` clean sections pinned in `MV-146`/`MV-149` (`output/moves/mv149-r313/freeze.json` pinned by SHA-256 `57e10de1…`):
     - **Fast shortlist (zero retraining, zero recomputation drift):** reuses the exact deterministic `MV-148` top-4 candidate sentence IDs per section pinned in `output/moves/mv149-r313/freeze.json` (`181` perturbed + `181` clean = `362` main sections; presented in natural reading order inside the section and listed as `4` candidate sentence IDs in a deterministic seeded order blind to `fast_rank` and blind to perturbed/clean status).
     - **Listwise comparative prompt (`362` main sections + `30` deterministic repeat sections [`15` perturbed + `15` clean, seed `150003`] + `16` code-authored synthetic listwise controls [`8` clean + `8` misplaced, each with `4` listed candidate IDs, zero corpus text] = `408` calls/reader):** shows the full section (`P1..Pm`, `S1..Sk`), lists the `4` candidate sentence IDs (`C1..C4`), and asks the local LLM (`c0.qwen3.8-27b-hq` on `c0`, `c2.gemma-26b` on `c2`; `temperature = 0`, `max_tokens = 1024`, `attempts = 2`, `timeout = 180 s`) to compare the `4` candidates side-by-side and return strict JSON `{"has_misplaced": bool, "misplaced_sentence_id": "S#"|null, "target_paragraph": "P#"|null, "confidence": "high"|"medium"|"low", "reason": "<short>"}` (requiring `misplaced_sentence_id` to be one of the `4` listed candidates and `target_paragraph != current_paragraph` iff `has_misplaced` is `true`, and both `null` iff `false`; explicitly noting that clean sections have no misplaced sentence and should return `has_misplaced: false`).
     - **Three primary operational arms (`2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 docs, deterministic seeds `150100`–`150102`):** `qwen_listwise_top4`, `gemma_listwise_top4`, and `consensus_listwise_top4` (flags only when both valid readers flag the exact same `misplaced_sentence_id`). Metrics: `TP`, `FP_clean`, `FP_wrong_sent_in_perturbed`, `R_exact = TP / 181`, `P_op = TP / (TP + FP_clean + FP_wrong_sent_in_perturbed)`, `FF_clean_per_doc = FP_clean / 40`, `FF_total_per_doc`, and paired whole-document cluster bootstrap `Δ_R_exact` against audited `MV-149` `qwen_top4_argmax_fixed_ge6` (`TP = 50 / 181 = 0.2762`, reconstructed per-doc from pinned `output/moves/mv149-r313/qwen_reads.jsonl` + `freeze.json` and verified against `mv149-r313/results.json`).
     - **Descriptive beside (deciding nothing):** `high_confidence_only` per reader, `union_listwise_top4` (tie-break to `qwen`), `target_home_accuracy_given_tp` / `R_exact_and_home`, `slot_bucket` (`start`/`middle`/`end`) breakdown, and wall-clock speedup vs `MV-149`.
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures):**
     - `verifier_validity_verdict` (`5` bars per reader via exact `Fraction`: `main_parse_rate >= 0.98` over `362` sections, `synthetic_accuracy >= 0.85` over `16` items, `repeat_answered_twice >= 0.90` [`>= 27/30`], `repeat_decision_agreement >= 0.85` on exact `(has_misplaced, misplaced_sentence_id)`, `zero_unmapped_ids = 100%`): `both_verifiers_valid`, `one_verifier_valid`, or `neither_verifier_valid`.
     - `listwise_two_layer_operational_verdict` (valid verifiers only): `not_measured` (if `neither_verifier_valid`), `listwise_two_layer_clears_g05_bar` (any valid primary arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean/doc <= 1.0`), `listwise_two_layer_improves_over_mv149` (not `clears`, AND any valid primary arm has `P_op >= 0.70`, `FF_clean/doc <= 1.0`, `R_exact >= 0.35`, AND paired `Δ_R_exact` over `MV-149` `qwen_top4_argmax_fixed_ge6` has CI lo `> 0.0`), or `listwise_two_layer_insufficient_for_g05` (otherwise).
  3. **Terminal stop & execution order:** Step 1 (`R313/A693`, CPU-only blind freeze, D-034, `$0.00` USD, blocked sockets, zero real-text LLM calls, zero label/ceiling peeking, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (parallel `c0.qwen3.8-27b-hq` + `c2.gemma-26b` under `gq` with D-089 unloads, stocking both `c0` and `c2` per D-102, CPU `score` & results record) → independent D-023 clean-room audit. If `MV-150` returns `listwise_two_layer_insufficient_for_g05`, cross-paragraph misplacement flagging via zero-shot local `26B–27B` verification closes as an exhausted Stage-1 branch on Public OOD-01 (feeding the `G-05` gate-readiness brief without further zero-shot prompt iterations). No flag, gate, or default changes; LLM-built and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-185 — MV-151: Stage-1 self-supervised fine-tuned `ModernBERT-large` cross-encoder for cross-paragraph misplacement flagging and clean-section false-flag check on Discovery 5-fold CV and Public OOD-01 (2026-12-22, planner, supervised round 91; delegated, D-031; under D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184)

- **Found:** Audited `MV-150` (`PR #1772`, merge `83fda3c2`, independent D-023 clean-room audit `ready` `issuecomment-7971404901`, `0` blocking / `0` material / `0` nit, `449/449` non-path JSON leaves bitwise-exact) returned `verifier_validity_verdict = neither_verifier_valid` (`qwen` `main_parse_rate = 347/362 = 0.9586`, `gemma` `328/362 = 0.9061`, both `< 0.98`) and `listwise_two_layer_operational_verdict = not_measured`, with descriptive `qwen` falling `-8.3 pp` below `MV-149` (`R_exact = 0.1934` vs `0.2762`, `Δ = -0.0829 [-0.1374, -0.0312]`) and `gemma` remaining at `P_op = 0.4862`. Across `MV-146`–`MV-150`, zero-shot local `26B–27B` LLM verification is now closed as exhausted on Public OOD-01 (best `MV-149` `qwen_top4_argmax_fixed_ge6`: `P_op = 0.8065`, `FF_clean/doc = 0.0750`, `R_exact = 0.2762`, `1h 13m` per `40` docs), while frozen fast linear features (`MV-148`) reached `top4_recall_ceiling = 81.22%` (`147/181`) but only `P@R50 = 0.3463` (`FF/doc@R50 = 3.3500`). The one untested Stage-1 fast-layer mechanism that requires zero human labels, `$0.00` USD cloud spend, and zero `test_half` access is a **fine-tuned local `ModernBERT-large` (`395M`) sentence-in-paragraph cross-encoder** trained strictly on self-supervised synthetic cross-paragraph relocations from the `24` Discovery documents and transferred zero-shot to the exact pinned `40` Public OOD-01 documents (`181` perturbed + `181` clean sections).
- **Decided (Discovery 5-fold CV + Public OOD-01 zero-shot evaluation, `$0.00` USD, offline local `ModernBERT-large` `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13` via `/work/embed-write-train/venv/bin/python` on `gpu.3090:1` under `gq`, zero LLM calls, locked private `test_half` (`29` docs) and `MV-33` (`7` docs) completely untouched; before any Step 2 run):**
  1. **New row `MV-151`** trains and evaluates a binary `ModernBERT-large` sentence-in-paragraph cross-encoder on the exact pinned populations of `MV-148`/`MV-149`:
     - **Training & CV (Discovery `24` docs, `5` document-held-out folds verbatim from `MV-84`/`MV-135`/`MV-148`):** within each training fold (`~19` docs), deterministically generate self-supervised cross-paragraph relocation training pairs (positive = sentence relocated from another paragraph of the same multi-paragraph section into a host paragraph; negative = native sentences in their true paragraph, balanced/weighted deterministically inside the freeze; **zero** Public OOD-01 text ever enters training or threshold selection). Input format: `[TARGET] <candidate sentence> [/TARGET] [PARAGRAPH] <host paragraph with candidate replaced by [SLOT]> [/PARAGRAPH]`, max length `512` tokens, `bf16`, `sdpa`, `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`, `warmup = 0.1`, `epochs = 5`, `batch_size = 16`, deterministic per-fold seeds `151000..151004`; `5` fold fits total, runnable in parallel across `2` `3090`s in Step 2).
     - **Threshold calibration (Discovery OOF only, zero Public OOD-01 peeking):** compute Discovery 5-fold OOF section-argmax scores on the pinned Discovery evaluation sections (`MV-148`), and freeze a single operational threshold `tau_oof` per arm maximizing Discovery OOF `R_exact` subject to Discovery OOF `P_op >= 0.70` and `FF_clean/doc <= 1.0` (fallback: highest-`P_op` threshold with `FF_clean/doc <= 1.0` if none clears `P_op >= 0.70`, recorded explicitly).
     - **Public OOD-01 zero-shot evaluation (`40` docs, exact `181` perturbed + `181` clean sections pinned in `output/moves/mv149-r313/freeze.json` `sha256: 57e10de1…`):** score with the `5`-fold mean probability ensemble (`0` overlap with `29` `test_half`, `24`/`33` discovery, `7` `MV-33`). Two primary operational arms (`2,000`-draw whole-document cluster bootstrap over `40` docs, deterministic seeds `151100`–`151102`):
       - `xenc_all_argmax_tau_oof`: score every sentence in the section, take section `argmax`, flag iff `prob >= tau_oof`.
       - `xenc_top4_argmax_tau_oof`: restrict to the pinned `MV-148` top-4 candidates per section, take `argmax`, flag iff `prob >= tau_oof`.
     - **Paired comparisons (same `2,000`-draw whole-doc bootstrap):** paired `Δ_R_exact` vs audited `MV-149` `qwen_top4_argmax_fixed_ge6` (`50/181 = 0.2762`, reconstructed from pinned `output/moves/mv149-r313/qwen_reads.jsonl` + `freeze.json`), and paired `Δ_PR_AUC` vs audited `MV-148` `local_coherence_full` fast linear proposer on Public OOD-01.
     - **Descriptive beside (deciding nothing):** Discovery 5-fold OOF `PR-AUC`, `ROC-AUC`, `P@R50`, `FF/doc@R50`, `R_exact`/`P_op`/`FF_clean/doc` at `tau_oof`; Public OOD-01 `PR-AUC`, `ROC-AUC`, `P@R50`, `FF/doc@R50`, `slot_bucket` (`start`/`middle`/`end`) breakdown, per-fold OOD variance, and batched GPU inference latency (`ms/doc`) vs `MV-149`.
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures on Public OOD-01 primary arms at Discovery-frozen `tau_oof`):**
     - `xenc_operational_verdict`:
       - `xenc_clears_g05_bar`: any primary arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean/doc <= 1.0`.
       - `xenc_improves_over_mv149`: not `clears`, AND any primary arm has `P_op >= 0.70`, `FF_clean/doc <= 1.0`, `R_exact >= 0.35`, AND paired `Δ_R_exact` over `MV-149` `qwen_top4_argmax_fixed_ge6` has CI lo `> 0.0`.
       - `xenc_insufficient_for_g05`: otherwise.
  3. **Execution order:** Step 1 (`R313/A696`, CPU-only blind freeze, D-034, `$0.00` USD, blocked `LLAMASWAP_URL`, zero model weights loaded, zero GPU fits, zero real-data score/label peeking, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (parallel 5-fold `ModernBERT-large` GPU training across `2` `gpu.3090:1` leases under `gq`, stocking both 3090s per D-102, Public OOD-01 inference, CPU `score`, and results record) → independent D-023 clean-room audit. No flag, gate, or default changes; LLM-built/self-supervised and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-186 — MV-152: Stage-1 comparative two-paragraph `D-161`-initialized `ModernBERT-large` cross-encoder + `MV-148` top-4 fast fusion (terminal synthetic single-sentence placement run, 2026-12-23, planner, supervised round 95; delegated, D-031; bounded advisory consultation on `gemini-4-carbon-high` per D-128 Case 2 — keystone strategy inflection point after seven consecutive `insufficient_for_g05` placement experiments `MV-145`–`MV-151`; under D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184, D-185)

- **Found:** Audited `MV-151` (`PR #1775`, merge `a976c223`, independent D-023 clean-room audit `ready` `issuecomment-7975194453`, `0` blocking / `0` material / `0` nit, `301/301` JSON leaves bitwise-exact) returned **`xenc_operational_verdict = xenc_insufficient_for_g05`**: Discovery 5-fold OOF `PR-AUC = 0.1765`, `ROC-AUC = 0.7497`, fallback `tau_oof = 1.0` (`oof_tp = 1, oof_fp_clean = 1`); Public OOD-01 zero-shot (`40` docs, `181` perturbed + `181` clean sections, `5,868` sentences/arm) `PR-AUC = 0.1052` `[0.0835, 0.1410]`, `ROC-AUC = 0.7504` `[0.7153, 0.7830]`, paired `Δ_PR_AUC = -0.0263` `[-0.1069, 0.0535]` vs `MV-148` (`0.3109` on the `1,657` Part B eligible subset → `0.2845` for `MV-151`), and `0` sentences flagged at `tau_oof = 1.0` (`R_exact = 0.0000`, `Δ_R_exact = -0.2762` vs `MV-149` `qwen_top4_argmax_fixed_ge6`). Controlled contrast against `MV-99` (exact same `ModernBERT-large` on the exact same `24` Discovery docs / `5` folds, which reached Discovery `PR-AUC = 0.3733` standalone / `0.4578` fused) isolated three concrete defects in `MV-151`: (1) **no destination-paragraph comparison** (`MV-151` scored `(s, P_own)` in isolation, never seeing `P_{q*}`, contradicting `architecture.md` §1/§5.4's comparative "fits better in another paragraph" definition), (2) **cold-start MLM on 1 static swap draw per sentence** (`~1,156–1,720` sentences/fold) instead of initializing from fold-matched `D-161` move-trained `ModernBERT-large` (`output/moves/mv135-r313/fold-{k}/fold-{k}/shared-s84002.safetensors`, verified converged across all `5` folds `0..4`; seeds `84001`/`84003` had single-fold collapses and are NOT used), and (3) **calibration/objective mismatch** (`1:1` pairwise BCE calibrated via raw sigmoid `max_s` across all `16–50` unscreened sentences rather than `MV-148` top-4 shortlisted candidates with within-section margin).
- **Decided (Discovery 5-fold CV + Public OOD-01 zero-shot evaluation, `$0.00` USD, offline local `ModernBERT-large` + fold-matched `mv135-r313` `shared-s84002.safetensors` via `/work/embed-write-train/venv/bin/python` on `gpu.3090:1` under `gq`, zero LLM calls, locked private `test_half` (`29` docs) and `MV-33` (`7` docs) completely untouched; before any Step 2 run):**
  1. **New row `MV-152`** tests the one remaining untested fast-layer comparative cross-encoder architecture on the exact pinned populations of `MV-148`/`MV-149`:
     - **Comparative two-paragraph input (`max_length = 768`, near-zero truncation):** `[TARGET] <candidate sentence s> [/TARGET] [OWN] <host paragraph P_own with s replaced by [SLOT]> [/OWN] [ALT] <best alternative paragraph P_{q*} in the same section> [/ALT]`, where `q* = argmax_{q != own} cos(u_s, mu_q)` via LOO document-centered `BGE-M3` (purely deterministic from existing embeddings; zero label peeking).
     - **Fold-matched `D-161` initialization & multi-epoch hard-negative training (`24` Discovery docs, verbatim `5` folds):** initialize fold `k`'s encoder backbone strictly from `output/moves/mv135-r313/fold-{k}/fold-{k}/shared-s84002.safetensors` (matching the exact doc-held-out split so zero validation docs ever entered backbone pretraining). Train `4` epochs (`encoder_lr = 2e-5`, `head_lr = 1e-4`, `weight_decay = 0.01`, `warmup = 0.1`, `bf16`, `sdpa`, `batch_size = 16`, deterministic per-fold seeds `152000..152004`) on dynamic multi-epoch relocations (`4` perturbed views/section/epoch: planted intruder `(s*, P_dest, P_{q*})` as `y=1` + top-3 same-section hard negatives as `y=0`, plus `1` clean unperturbed section view/epoch's top-4 hard negatives as `y=0`) using `BCEWithLogitsLoss` + pairwise within-section margin ranking loss (`max(0, 1.0 - (logit_pos - logit_hard_neg))`). **Zero** Public OOD-01 text ever enters training, fusion fitting, or threshold selection.
     - **Discovery 5-fold OOF top-4 calibration & fusion (zero OOD-01 peeking):** on paired Discovery perturbed + clean multi-paragraph evaluation sections equipped with out-of-fold `MV-148` top-4 candidate shortlists, fit a `3`-feature out-of-fold L2-regularized logistic combiner (`C in {0.1, 1.0, 10.0}` selected on Discovery training folds) over `[comp_logit, comp_logit - second_best_comp_logit_in_sec, mv148_fast_logit]` and freeze one operational threshold `tau_oof` per primary arm maximizing Discovery OOF `R_exact` subject to Discovery OOF `P_op >= 0.70` and `FF_clean/doc <= 1.0` (fallback: highest-`P_op` threshold with `FF_clean/doc <= 1.0` if none clears `P_op >= 0.70`, recorded explicitly).
     - **Public OOD-01 zero-shot evaluation (`40` docs, exact `724` perturbed + `724` clean `MV-148` top-4 candidates pinned in `output/moves/mv149-r313/freeze.json` `sha256: 57e10de1…`, `0` overlap with `29` `test_half`, `24`/`33` discovery, `7` `MV-33`):** score with the `5`-fold mean ensemble. Two primary operational arms (`2,000`-draw whole-document cluster bootstrap over `40` docs, deterministic seeds `152100`–`152102`):
       - `comp_xenc_top4_argmax_tau_oof`: standalone comparative cross-encoder logit + section-gap score over the pinned top-4 shortlist, section `argmax`, flag iff `score >= tau_oof`.
       - `comp_xenc_mv148_hybrid_top4_argmax_tau_oof`: `3`-feature Discovery-OOF-fitted logistic combiner over `[comp_logit, comp_gap, mv148_fast_logit]` on the pinned top-4 shortlist, section `argmax`, flag iff `prob >= tau_oof`.
     - **Paired comparisons (same `2,000`-draw whole-doc bootstrap):** paired `Δ_R_exact` vs audited `MV-149` `qwen_top4_argmax_fixed_ge6` (`50/181 = 0.2762`), and paired `Δ_PR_AUC` vs audited `MV-148` `local_coherence_full` on the exact `724` perturbed + `724` clean top-4 candidates (plus descriptive `PR-AUC`/`ROC-AUC`, `slot_bucket` `start`/`middle`/`end` breakdown, per-fold OOD variance, and batched GPU inference latency `ms/doc` vs `MV-149`).
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated on unrounded figures on Public OOD-01 primary arms at Discovery-frozen `tau_oof`):**
     - `comp_xenc_operational_verdict`:
       - `comp_xenc_clears_g05_bar`: any primary arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean/doc <= 1.0`.
       - `comp_xenc_fast_replaces_or_beats_mv149`: not `clears`, AND any primary arm achieves `P_op >= 0.70`, `FF_clean/doc <= 1.0`, `ensemble_5fold_sum_ms_per_doc < 5000.0`, AND either (`R_exact >= 0.30` with paired `Δ_R_exact` vs `MV-149` CI lo `>= -0.03`) OR (`R_exact >= 0.35` with paired `Δ_R_exact` vs `MV-149` CI lo `> 0.0`).
       - `comp_xenc_insufficient_close_synthetic_placement`: otherwise.
  3. **Binding terminal pivot rule:** `MV-152` is the **final** synthetic single-sentence within-section misplacement modeling row. Immediately upon `MV-152`'s D-023 audit — under **any** of the three verdicts — close synthetic placement iteration and proceed to **`MV-153`** (`D-161` Missing-Move operational check on Discovery CV + Public OOD-01, pure CPU, `$0.00` USD) followed by the **`G-05` Gate-Readiness Brief (`[A→H]`)** for the operator.
  4. **Execution order:** Step 1 (`R313/A699`, CPU-only blind freeze, D-034, `$0.00` USD, blocked `LLAMASWAP_URL`, zero model weights loaded, zero GPU fits, zero real-data score/label peeking, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (parallel 5-fold GPU training across `2 × gpu.3090:1` under `gq`, stocking both `3090`s per D-102, Public OOD-01 top-4 inference, CPU `score`, and results record) → independent D-023 clean-room audit. No flag, gate, or default changes; self-supervised / LLM-built and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-187 — MV-153: Stage-1 `D-161` Missing-Move Operational Check on Discovery 5-fold CV and Public OOD-01 (pure CPU, `$0.00` USD, 2026-12-23, planner, supervised round 107; delegated, D-031; directly executing D-186's binding terminal pivot rule; under D-034, D-023, D-039, D-050, D-069, D-081, D-161, D-171, D-176, D-186)

- **Found:** Audited `MV-152` (`PR #1780`, merge `98cb62a4`, independent D-023 clean-room audit `ready` `0/0/0` `issuecomment-7980804615`, `321/321` JSON leaves byte-identical, `125/125` markdown parity checks, `0` privacy hits) returned **`comp_xenc_operational_verdict = comp_xenc_insufficient_close_synthetic_placement`** (standalone `R_exact = 0.0276` `[0.0058, 0.0517]`, `P_op = 0.2500` `[0.0769, 0.4768]`, `FF_clean/doc = 0.1750`, `Δ_R_exact = -0.2486` vs `MV-149`; 3-feature hybrid `0` flagged at `tau_oof = 0.5568`, `Δ_PR_AUC = +0.0339` `[0.0007, 0.0745]` over `MV-148`, `46.06×` faster than `MV-149`). Under **D-186's binding terminal pivot rule**, synthetic single-sentence within-section misplacement iteration is now closed across all eight audited Stage-1 runs (`MV-145`–`MV-152`), and the project pivots immediately to the remaining untested half of `G-05` on the frozen `D-161` scheme: **missing-move detection** (`MV-153`), followed immediately by the **`G-05` Gate-Readiness Brief (`[A→H]`)** for the operator.
- **Decided (pure CPU only, `$0.00` USD, zero GPU fits, zero LLM calls, locked private `test_half` (`29` docs) and `MV-33` (`7` docs) completely untouched; before any Step 2 run):**
  1. **New row `MV-153`** tests Stage-1 missing-move operational flagging (`docs/architecture.md` §6's actual `G-05` bars: **`Precision >= 0.70` at `Recall >= 0.50`** on perturbed sections AND **`<= 1.0` false flag per unperturbed document**) and size-bias-free within-role predictability (`presence_macro_auc` beyond `length_base_rate` and `bge_topic`) on the frozen **`D-161` `9`-role + `8`-mark scheme** across both **Discovery 5-fold CV** (`24` docs, `327` sections, `6,037` sentences; `MV-134` `table-discovery.jsonl` + `MV-135` 5-fold OOF) and **Public OOD-01 zero-shot** (`40` docs, `259` sections, `3,360` sentences; `MV-134` `table-public.jsonl` + `MV-141`-cleared `MV-135` production serve bundle), reusing pinned `MV-142` (`output/moves/mv142-r313/freeze.json`) splits, `BGE-M3` vectors, and exact `MV-87`/`MV-91` pure-NumPy L2-logistic regression methodology without modifying any prior `experiments/*.py`:
     - **Substantive roles (`R = 8`, excluding `other`):** `propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`. **Marks (`8`):** `hedged`, `epistemic_certainty`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`.
     - **Perturbation & negative controls (`MV-91` Part B operational protocol):** for each eligible section with `2 <= |M(sec)| <= 7` substantive roles, single-role deletion removes all sentences of present role `r` (`S_{-r}`, recomputing length, remaining role/mark proportions, and remaining document-centered `BGE-M3` centroid) as positive `(S_{-r}, r)`; all genuinely absent substantive roles `c not in M(S_orig)` in unperturbed sections `S_orig` form the negative controls `(S_orig, c)`. Evaluated on **primary operational surface** `all_student_eligible` (`mv135_soft` on Discovery OOF, `mv141_soft` on Public OOD-01 zero-shot), with `all_student_eligible` `hard` and `teacher_eligible` (`teacher`, `student_soft`, `student_hard`) reported alongside.
     - **Five models (pure-NumPy L2-logistic, deterministic Newton-IRLS / Woodbury dual, `λ = 1.0` for length/moves/marks, `λ_topic = 10.0` for `bge_topic`, `max(|grad|) <= 1e-12`):** `length_base_rate`, `bge_topic`, `d161_move_cooc`, `d161_move_plus_marks`, and `hybrid_oof` (strictly nested inner-4-fold LOFO grid `w in {0.00, 0.05, ..., 1.00}` combining standardized `bge_topic` and `d161_move_plus_marks` logits, fit strictly on Discovery training folds; zero Public OOD-01 peeking).
     - **Discovery-OOF frozen operational calibration (`tau_oof`, zero OOD-01 peeking):** for each arm, select `tau_oof` strictly on Discovery 5-fold OOF maximizing operational Recall (`R_op`) subject to `P_op >= 0.70` and `FF_clean/doc <= 1.0` (deterministic fallback: highest-`P_op` threshold with `FF_clean/doc <= 1.0` if none clears `P_op >= 0.70`, recorded explicitly), and apply `tau_oof` zero-shot to full-Discovery-trained models on Public OOD-01 (`40` docs). Also report `precision_at_recall_50`, `FF_clean/doc@R50`, `max_recall_at_1ff_per_doc`, Task A `missing_pair_acc`, and size-bias-free Task B `presence_macro_auc` + paired deltas (`2,000`-draw whole-doc cluster bootstrap, deterministic seeds `153100`–`153400`).
  2. **Exhaustive frozen verdicts (fixed before any Step 2 run, evaluated unrounded on Public OOD-01 zero-shot `all_student_eligible` `soft` at Discovery-frozen `tau_oof`):**
     - `missing_move_g05_operational_verdict`:
       - `clears_g05_missing_move_bar`: any `D-161` arm (`d161_move_cooc`, `d161_move_plus_marks`, or `hybrid_oof`) clears `P_op >= 0.70`, `R_op >= 0.50`, AND `FF_clean/doc <= 1.0`.
       - `partial_operational_signal_below_g05`: not `clears`, AND any `D-161` arm achieves `P_op >= 0.70`, `FF_clean/doc <= 1.0`, AND `R_op >= 0.25`.
       - `missing_move_insufficient_for_g05`: otherwise.
     - `missing_move_beyond_topic_verdict` (Task B size-bias-free `presence_macro_auc` on Public OOD-01 `all_student_eligible` `soft`):
       - `d161_moves_add_beyond_topic`: paired `Δ_presence_macro_auc` (`hybrid_oof - bge_topic` OR `d161_move_plus_marks - bge_topic`) 95% CI lo `> 0.0` AND point `>= 0.02`.
       - `d161_moves_marginal_or_redundant_vs_topic`: otherwise.
  3. **Execution order:** Step 1 (`R313/A706`, CPU-only blind freeze, D-034, `$0.00` USD, blocked sockets, zero real-data label/prediction/vector-value reads, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (pure CPU `run`, `$0.00` USD, results record) → independent D-023 clean-room audit → **`G-05` Gate-Readiness Brief (`[A→H]`)** for the operator. No flag, gate, or default changes; strictly LLM-built and provisional, no person judged a sentence, not a `G-05` pass.
- **Overturn:** the loop-manager any item (D-031), before Step 2 runs.

## D-188 — Refine the limitation definition from the operator's MV-139 answers before testing agreement on held-out text (2026-12-23, operator ruling via loop-manager; supersedes D-168's closure of limitation refinement under D-167 and D-034)

- **Operator's words:** "i think based on my answers we should define the limitation better"
- **Observed basis (`docs/discovery/mv139-limitation-page-results-r313.md`, one person on `30` public sentences):**
  - On the `11` sentences where Gemma and Qwen agreed (`both` + `neither`), both matched the operator `10 / 11` (`90.9%`).
  - On the `17` `differ` sentences (operator `7` yes / `10` no), Gemma had `0` false negatives (`11/11` yes recall) but `10` false positives (too broad), while Qwen had `2` false positives but `7` false negatives (too narrow).
  - The operator ruled that criticism of other people's work does **not** count as a limitation.
- **Decided:**
  1. Do not leave the limitation definition as-is after D-168's closure. Use the operator's `MV-139` answers on the `30` public sentences (especially the `17`-sentence `differ` boundary: `7` operator-yes vs `10` operator-no, plus the "no criticism of other people's work" rule) to derive a sharper, explicit limitation definition with clear inclusion and exclusion criteria.
  2. One bounded advisory `gemini-4-carbon-high` consultation is permitted for the taxonomy/prompt-definition boundary if helpful (keystone definition design per D-128 / aligned practice); record the 1-line reason.
  3. **Zero data-leakage evaluation rule (D-034, D-167):** any test of the refined definition (inter-reader agreement between local models and/or operator check) must run on **held-out documents whose sentences did not appear on the `MV-139` page**, under a blind freeze before any run. Keep `MV-153` and the `G-05` brief on track; schedule the limitation-definition refinement beside or right after them.
- **Overturn:** the operator only.

## D-189 — MV-154: Refined 3-gate `states_a_limitation` definition and zero-leakage held-out evaluation on `public.jsonl` (2026-12-23, planner, supervised round 110; delegated, D-031; bounded advisory consultation on `gemini-4-carbon-high` per D-128 Case 1 / D-188 — keystone taxonomy and prompt-definition design from the operator's `30` `MV-139` answers before freezing held-out evaluation; under D-188, D-167, D-162, D-161, D-034, D-023, D-050, D-069, D-081, D-089, D-102)

- **Found:** Error-pattern analysis of the `30` public `MV-139` sentences (`11` operator `Yes`, `17` `No`, `2` `Not sure`, plus operator general ruling *"Does criticism of other people's work count as a limitation? → No"*) isolated three orthogonal gates separating limitations from false positives plus two reader-specific failure modes:
  1. **Gemma's `10` FPs (`9` on `differ`, `1` on `both`):** phenomenon/historical/target-subject trouble (`5/10`), polemical/philosophical/institutional critique in essay/book register (`3/10`), and overcome-in-sentence obstacles or completed sensitivity checks (`2/10`), plus ignoring external-literature exclusions when `near_misses` lacked external-work examples.
  2. **Qwen's `7` FNs and `2` FPs:** catastrophic-defect over-narrowing (`3/7` core FNs rejecting formal non-invariance ceilings, inferential ceilings, and modeling-choice dependence), external-literature exclusion mismatch against unguided clicks (`4/7`), completed sensitivity check (`1/2` FP), and neighbor context bleed (`1/2` FP where `SENTENCE` is neutral setup and `Context after` opens with `"However, ..."`).
  3. **Held-out population premise check (`0` held-out texts opened):** `output/moves/mv136-r313/public.jsonl` (`sha256: 81f2d74e…`, `40` Public OOD-01 docs: `30` arXiv `2,520` sentences + `10` Gutenberg books `840` sentences = `3,360` sentences) has **`0` overlap** with `MV-139` (`mv139-r313` and `mv139b-r313`), `mv136-r313/sample.jsonl` (`40` docs), Discovery (`24`/`33` docs), locked `test_half` (`29` docs), and `MV-33` (`7` docs), and already has stored `MV-134` Wording-M role labels in `output/moves/mv134-r313/table-public.jsonl` (`sha256: 665f29fd…`, zero role requests needed).
- **Decided (held-out `MV-154`, `$0.00` USD, local `c2.gemma-26b` & `c0.qwen3.8-27b-hq` under `gq` with D-089 unloads stocking both 3090s per D-102; zero `MV-139` quotes in prompt or synthetic checks; locked `test_half` and `MV-33` untouched):**
  1. **Refined 3-gate `states_a_limitation` definition (`Arm V2`, drop-in `mv136_limitation_wording.json` schema, verified `0` 4-gram overlap with `MV-139` sentences and `0` 5-gram overlap with `MV-139` paragraphs):**
     - **Gate 1 (Apparatus vs. World):** constraint must limit epistemological or analytical machinery (study design, data, model, estimator, proof, inferential reach, or demonstrated operational bottleneck), NOT real-world hardships, history, institutions, or classified error modes of the target system studied.
     - **Gate 2 (Ownership, honoring `D-188` `general = No`):** must bound this work's own study/data/model/claims/benchmarks or state an intrinsic formal/inferential ceiling of an analyzed procedure, NOT critique external prior studies, motivating baselines, or rival authors/schools.
     - **Gate 3 (Unresolved, on `SENTENCE` itself):** must remain open/binding in `SENTENCE` itself (not overcome in a `"but/yet"` clause, prevented by design, motivating a completed robustness check, or bleeding from `Context before`/`Context after`). Non-catastrophic formal/inferential ceilings and operational bottlenecks count as `yes`.
     - Includes `4` newly invented synthetic positive examples and `6` newly invented synthetic near-misses covering all five hard exclusions.
  2. **Paired held-out design on all `40` docs (`3,360` sentences) of `output/moves/mv136-r313/public.jsonl`:**
     - Run both **`Arm V1` (`mv136_baseline`, pinned `mv136-r313/wording.json` `sha256: 1c991c8c…`)** and **`Arm V2` (`mv154_refined`)** on `c2.gemma-26b` and `c0.qwen3.8-27b-hq` (`550` calls/arm/reader including `10%` repeats + `24`-item binding synthetic rule-check gate on `Arm V2` = `1,124` short mark calls/reader; `~11 min` on `c2`, `~27 min` on `c0`).
     - **Binding validity & synthetic rule-check gates (evaluated before any agreement score, exact `Fraction`, at most `1` repair):** per `(reader, arm)` `answered >= 0.95`, `repeat_answered_twice >= 0.95`, `repeat_same >= 0.90`; on `Arm V2`'s `24` synthetic items (`8` positive + `16` negative incl. `6` external-work/polemic and `2` no-context-bleed), each reader must score `>= 21/24` (`0.875`) overall AND `>= 5/6` on external-work + polemic exclusions.
     - **Primary agreement, paired-delta, and role-complementarity metrics (`2,000`-draw stratified whole-document cluster bootstrap over `40` docs):**
       - Absolute `kappa(V2) >= 0.60` (unrounded `Fraction`), paired `Δ_kappa = kappa(V2) - kappa(V1) >= +0.10` with 95% CI lo `> 0.0`, non-degenerate `mean_yes_rate(V2) in [0.02, 0.15]`, and reader yes-rate ratio `<= 2.0`.
       - Role complementarity diagnostic against stored `MV-134` `table-public.jsonl` (`beside_share >= 0.35`, `beside_of_all >= 0.01`, `beside_docs >= 10`).
     - **Exhaustive frozen Step-2 verdicts:** `not_measured` / `definition_agreed_and_adds_beyond_role` / `definition_agreed_largely_covered_by_role` / `definition_below_agreement_bar`.
  3. **`[A→H]` operator review page pre-gate (D-079, D-080):** build a fresh `30`-sentence held-out operator review page strictly from `public.jsonl` (`0` overlap with `MV-139`) **ONLY IF** Step 2 returns `definition_agreed_and_adds_beyond_role` or `definition_agreed_largely_covered_by_role`; otherwise close `MV-154` terminally without spending operator time.
  4. **Execution order:** Step 1 (`R313/A708`, pure CPU blind freeze, D-034, `$0.00` USD, blocked sockets, zero real-data text/label peeking, zero LLM calls, synthetic tests only) → independent D-034 blind-freeze audit & merge → Step 2 (parallel `c0` + `c2` local runs with D-089 unloads + CPU `score` + results record) → independent D-023 clean-room audit → conditional `[A→H]` held-out page. No flag, gate, or default changes.
- **Overturn:** the operator for `D-188` core requirements; the loop-manager for protocol details (D-031) before Step 2 runs.

## D-190 — MV-123 Step 2 may run and G-05 re-scoped to high-precision low-recall advisory flags (2026-12-23, operator ruling via loop-manager; settles [A→H] G-05 Gate-Readiness Brief options B + C1 under D-119, D-172, D-186, D-187)

- MV-123 Step 2 is authorized for freeze 61a22b2c3109825c6e3fd978831f3eb647ab3d14a58220bce5cf2c19a87098b6.
- **Operator's words:** "As recommended" (in reply to recommended **Option B + Option C1** from `docs/discovery/g05-gate-readiness-brief-r313.md`).
- **Decided:**
  1. **Option B (`MV-123` Step 2 authorized):** Run the one-shot locked `test_half` (`29` documents) evaluation of the `MV-135`/`MV-141`-cleared production serve bundle under frozen `v4` (`freeze_sha256: 61a22b2c3109825c6e3fd978831f3eb647ab3d14a58220bce5cf2c19a87098b6`, `PR #1768`) to advance `G-01`/`G-04` independently of `G-05`.
  2. **Option C1 (`G-05` re-scoped):** Replace `G-05`'s proposed synthetic perturbation bar (`P >= 0.70 @ R >= 0.50, FF/doc <= 1.0`) with **high-precision, low-recall advisory flags** (`P >= 0.80`, `FF_clean/doc <= 0.50`, accepting conservative recall `R ~ 0.14–0.28` matching `MV-149` placement `P = 0.8065, FF = 0.0750, R = 0.2762` and `MV-153` missing-move `P = 0.8966, FF = 0.4500, R = 0.1393`). The planner reconciles `docs/todo-01-experiments.md` (`G-05`), `docs/architecture.md` (if needed), and `docs/todo-09-corpus.md` accordingly.
- **Overturn:** the operator only (withdrawing `MV-123` Step 2 authorization requires deleting `experiments/preregistration/d119_mv123_operator_authorization.json` on `origin/main`).

## D-191 — Formalize G-04, keep G-01 provisional while unblocking downstream gates, advance G-05 (C1), and standing delegation to proceed with recommended routing options without waiting (2026-12-24, operator ruling via loop-manager; settles [A→H] G-01/G-04 Gate-Readiness Brief options A + B1 + C1 under D-031, D-039, D-100, D-161, D-170, D-190)

- **Operator's words:** "As recommended. We shall proceed with recommended, option and not wait for my answer in similar cases in future. Just record the decision and tell it in next checkup."
- **Decided — `G-01`/`G-04`/`G-05` (`A + B1 + C1` from `docs/discovery/g01-g04-gate-readiness-brief-r313.md`):**
  1. **Option A (`G-04` formalization):** Confirm `G-04`'s visibility policy (`<= 10%` immediate, `10%–30%` confidence cutoff, `> 30%` hide; `states_own_conclusion` uses threshold `0.50`, where locked `test_half` error is `9.88% <= 10%`). Treat `G-04.3` as a `D-100` touchpoint (consistent with `D-170`), not a large expert ground-truth test set. Authorize updating the `doc-review` template pin (`LP-27`), building the `G-04.5` `~50`-flag redundancy review page (`D-079`, `D-080`), and implementing/running the frozen `G-04` aggregator to write `experiments/results/G-04.md` for final verdict `G-04.6`.
  2. **Option B1 (`G-01` disposition):** Keep `experiments/results/G-01.md` as `run, not passed` (provisional) for the older epistemic-dimension detectors, and explicitly **unblock formal `G-04`, `G-03`, and `G-05` runs** under the `D-039`/`D-161` move-and-mark scheme.
  3. **Option C1 (`G-05` advancement):** Alongside `G-04`, advance `G-05` under the re-scoped `D-190` Option C1 bar (`P >= 0.80, FF <= 0.50/doc, R ~ 0.14–0.28`) toward `G-05.3` (`20` real-draft flags review page) and `G-05.4`.
- **Decided — Standing delegation for similar future routing/brief decisions (extends D-031):**
  4. When a future `[A→H]` readiness brief, milestone routing choice, or operational threshold/scoping decision has a clear evidence-backed recommended option, **do not park the loop in `wait (operator-ruling)`**. Proceed with the recommended option, record a dated decision in `docs/decisions.md` (with `delegated, D-191` and `Overturn: the operator`), and surface it prominently at the next operator checkup.
  5. **Boundaries preserved:** Agents still never act as a human judge on review pages (`G-04.5`, `G-05.3`, etc.), never label LLM-built outputs as "expert", never violate privacy/I9 or `merge_guard` operator-only paths, and never open locked one-shot splits without explicit operator authorization where a code lock requires it.
- **Decided — Burning mode & model distillation priority (operator directive, 2026-12-24):**
  6. **Operator's words:** "We should switch to burning mode and not widen the project unless necessary. I would like to proceed to model distillation soon"
  7. **Burning mode (no new discovery widening):** Stop adding new exploratory `MV-*` or side-study rows on reconcile unless strictly required to unblock a formal gate or model distillation. Focus on closing existing open backlog rows instead of widening scope.
  8. **Shortest path to live model distillation:** Prioritize closing `G-04` formalization (`LP-27` / `G-04.5` / `G-04.md`) and burning through the existing distillation & live-layer backlog (`PT-01`–`PT-05` production/ONNX export, `LY-01`–`LY-08` fast/slow layer wiring, and `DS-03`/`DS-04` scheduled multi-model-consensus distillation and drift reporting under D-170).
- **Overturn:** the operator only.

## D-192 — Post-distillation signal roadmap: fluff/conciseness, move-budget pacing, cross-section consistency, and Stage-2 source-coverage (2026-12-24, operator ruling via loop-manager; queued behind D-191 burning-mode distillation priority; under I8, I9, D-034, D-079, D-080)

- **Operator's words:** "My biggest frustration with llm's is that there is always too much fluff.. all responses are too long.. This is a real gap. And we would heaviliy benefit from this signal (also humans). I think it is worth trying to cover the 4 missing points." / "Yes, as recommended"
- **Sequencing rule (respects D-191 burning mode):**
  - **Do NOT interrupt or widen** the current `D-191` burning-mode critical path (`G-04` → `PT-01`–`PT-05` → `LY-01`–`LY-08` → `DS-03`/`DS-04` live model distillation).
  - Once `G-04` and core distillation/live-layer wiring land, build and validate these four local (`$0`, offline I9, diagnostic-only I8) signals in order, reusing existing stack models (`MV-135` roles/marks, `BGE-M3`, `DeBERTa-NLI`, `VF-03`):
    1. **Fluff / Conciseness / Information Density + Move-Budget & Length Pacing (first):**
       - *Fluff/conciseness:* fast structural-filler check (`other`/`signposting_or_metadiscourse` with zero substantive marks + low concrete-entity density + throat-clearing patterns) plus zero-delta unidirectional `DeBERTa-NLI` entailment (`preceding context => sentence`), with an optional slow local-LLM cut check only on flagged sentences; validate precision (`>= 80%` cuttable) on a short `~30`-sentence `doc-review` page (`D-079`, `D-080`).
       - *Move-budget & length pacing:* pure-CPU empirical per-section-type length and role-share envelopes fitted on corpus `MV-135` outputs, emitting quiet outlier hints only.
    2. **Cross-Section Numerical & Factual Consistency (second):** deterministic `(entity/metric, number, unit, date)` conflict check extending `VF-03`, plus `DeBERTa-NLI` contradiction check across `states_own_conclusion` / `report_finding` sentences between Summary, Results, and Conclusion.
    3. **Source-Coverage / Omission Check (third, when Stage-2 drafting `AD-*` begins):** `BGE-M3` top-3 retrieval + `DeBERTa-NLI` entailment (`draft => input_fact`) flagging unaddressed input notes/requirements/caveats.
- **Overturn:** the operator only.

## D-193 — Gate G-03 passed (`BAAI/bge-m3` independent sentences + `128`-dim PCA index; cold-load caveat accepted) (2026-12-24, operator ruling via loop-manager; settles G-03.6 under D-002, D-010, D-191)

- **Operator's words:** "as recommended" (accepting `pass G-03` on `output/g03-draft/g03_draft.md` with the one-time cold-load caveat).
- **Decided:**
  1. **Gate `G-03` reads `passed`** in `experiments/results/G-03.md`: keep `BAAI/bge-m3` independent sentence embeddings (`1024`-dim full, `128`-dim PCA for the `EX-01` exemplar index) and drop alternative encoders (`Qwen3-Embedding-0.6B`, `modernbert-embed-base`), contextual prefix, late chunking, ZCA whitening, and all-but-the-top (`BM-06`–`BM-09`, `MV-137`).
  2. **Cold-load caveat accepted:** Warm RTX 3090 latency (`0.1987 s/1k` words, p95 `0.3270 s/1k`) and first forward pass (`1.7067 s/1k`) are both well under `2.0 s/1k`; the one-time model weight load (`17.2887 s`, total `18.9955 s`) is accepted for a persistent embedding service (`EM-*`).
  3. **Operator-authorized merge (`D-002`/`D-010`):** `experiments/results/G-03.md` and `D-193` landed on `main` directly on the operator's explicit approval; the planner reconciles `docs/todo.md` and `docs/todo-01-experiments.md` (`G-03` / `G-03.6`).
- **Overturn:** the operator only.

## D-194 — Repetition signal surfaces repeated pairs objectively; do not judge intentionality vs redundancy (2026-12-25, operator ruling via loop-manager; refines G-04.5, RD-02, and repetition overlay under D-191)

- **Operator's words:** "i think the redundancy review is not sensemaking. it is important that the system shows repetitition. then based on that information intentional decision can be made if it is used or redundant. we should not try to judge if the repetition is ingentional or redundant."
- **Decided:**
  1. **Objective repetition surfacing only:** The repetition detector highlights both paired segments in-place to show *that* they repeat the same point, leaving the intentional-vs-redundant decision strictly to the writer (human or LLM). The system must **not** classify or suppress repetitions as "intentional" vs "redundant".
  2. **Backlog & gate reconciliation (`RD-02`, `G-04.5`, `G-04`):**
     - Close/supersede `RD-02` ("Slow layer separates repetition from an intentional recap") as out of scope by operator ruling (`RD-03` per-document user dismissal may remain optional).
     - Retire the intentional-vs-redundant framing of `G-04.5` (`g04-5-redundancy-r313-v2`). Any repetition check asks only whether the two highlighted segments repeat the same point (`Yes / No`), or `G-04.5` may be satisfied/waived under `OOD-06`–`08` (`93.8%–95.6%` recall, `97.1%` topical specificity, `bal_acc = 0.964` at cutoff `5.5625`) if the operator approves passing `G-04` directly.
     - **Operator direct observation on `g04-5-redundancy-r313-v2` (2026-12-25T05:46Z):** *"it recognizes repetition quite well"*. This satisfies `G-04.5` as an operator touchpoint (no rebuilt binary page needed).
     - **Path to `G-04` pass:** Build/run the frozen `G-04` aggregator (`experiments/gates/g04.py`) combining `MV-123` locked `test_half` (`role_kappa = 0.7460`, `6.45%` accepted error at `tau = 0.7302`, all `7` kept marks `< 7%` error, `states_own_conclusion` `9.88%` at `0.50`, `read_sentences_score_higher = false`), `OOD-06`–`08` fast repetition (`bal_acc = 0.964` at `5.5625`), and the operator's `G-04.5` confirmation above, and open the `experiments/results/G-04.md` (`passed`) verdict PR for operator-authorized merge (`D-002`/`D-010`) so `D-191` live distillation & layer wiring (`PT`/`LY`/`DS-03`/`DS-04`) unlocks immediately.
- **Overturn:** the operator only.

## D-195 — Park Gate G-05 (sequence-fit alarms) until definitions are sharpened; focus 100% on G-04 → live distillation → D-192 concrete signals (2026-12-25, operator ruling via loop-manager; supersedes D-191 Option C1 under D-191 burning mode)

- **Operator's words:** "i think these definitions are too ambiguous" / "yes, need to improve prior review" (after `G-05.3` real-draft review yielded `12/13` false flags and `0` helpful).
- **Decided:**
  1. **Park `G-05` & `G-05.3`:** Stop spending rounds or review pages on `G-05` sequence-fit ("missing move" / "placement") alarms until their definitions are sharpened later prior to any renewed human review. Do not wait on `g05-3-sequence-fit-r313-v2`.
  2. **100% burning-mode focus:** Put full priority on closing **`G-04`** (`D-194`), wiring live distillation & two-layer analysis (`PT-01`–`PT-05`, `LY-01`–`LY-08`, `DS-03`/`DS-04`), and then executing **`D-192`**'s concrete diagnostic signals (Fluff/Conciseness + Move-Budget Pacing → Cross-Section Consistency → Stage-2 Source-Coverage).
- **Overturn:** the operator only.

## D-196 — Claim plain model names and unload without a lease of its own (2026-12-25, operator via the gpuqueue session; amends D-089 and D-083's card-c0 replacement)

- **Operator's words (relayed by the gpuqueue session at the operator's request):** "(1) stop taking a c2.gemma lease just to unload a model; it holds a card for nothing. (2) Claim plain model names (llm=gemma-26b, not c2.gemma-26b) and send requests to $GQ_MODEL."
- **Decided:**
  1. **Plain claims:** every lane claims `llm=<model>` and sends requests to the id in `$GQ_MODEL` (`$GQ_MODELS` for several). No new code or packet hard-codes a card-prefixed id. gq and llama-swap place the model and evict only unbooked models, so D-089's "a lane on `llm=c0.<model>` may replace any unleased c0 model" no longer applies; no lane swaps models by hand. A card is named only when the work must stay on it, with the reason in the assignment.
  2. **Unload without a lease:** D-089's duty to unload stays; its command no longer takes a `gq run -c llm=...` lease. The run unloads as its last step inside its own lease with `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`; after a killed or stopped run, `scripts/llm_unload.py <model>` runs bare. Either way the model stays loaded while another lease, granted or queued, names it.
- **Not changed:** closed experiments (`MV-*`, `OOD-*`, `RD-02` and older rows) keep their frozen, hash-pinned commands and preregistrations; they are records, not to be rerun as written. Their tests compare against the old block, kept word for word in `tests/test_llm_unload.py`. A rerun of such a module, or a new one copied from it, uses this rule.
- **Overturn:** the operator only.

## D-197 — Strictly objective, descriptive signal labels across D-192 P1 and the workbench; no judgmental "filler/cuttable/trim/keep" labels (2026-12-25, operator ruling via loop-manager; refines D-192 P1 alongside D-194 and invariant I8)

- **Operator's words:** "The filler review. I think the findings are again valid. But I think labelling the segments as 'filler' is quite judgmental and might skew a model to act unwantedly. It should be more objective and label the segments as repetition, metadiscourse, etc.. without labelling the segments 'cuttable', 'trim', 'keep'. This is prose, text, typical academic writing..." / "There is no 'one' perfect 'answer/outcome' therefore we should not try to optimize text towards that. But highlighting repetition and low contextual value etc. is relevant and valuable. But the highlights should not be instructions to do anthing"
- **Decided:**
  1. **Operator validation of `D-192` P1 findings:** The operator confirmed the underlying detections on `d192-fluff-r313` are valid (no repeat review page needed for `D-192` P1).
  2. **Workbench-wide non-directive principle (extends D-194 & invariant I8):** There is no single "perfect" text outcome, so the system must **never** optimize text toward one ideal or issue prescriptive instructions to delete, trim, keep, or rewrite. Highlights and signals surface **objective, descriptive observations** (`repetition`, `metadiscourse`, `low_contextual_value`, `contextual_restatement`, etc.) — never judgmental labels (`"filler"`, `"fluff"`, `"cuttable"`, `"trim"`, `"keep"`) and never imperatives.
  3. **Code & UI reconciliation:** Rename/reframe `D-192` P1 signal labels, descriptions, and user-facing copy (and keep all future overlays/Stage-2 feedback signals) strictly descriptive and non-directive before live wiring.
- **Overturn:** the operator only.

## D-198 — Paired review pages and paired overlays must show both segments together without scrolling back and forth (2026-12-25, operator ruling via loop-manager; refines D-079/D-080 for cross-section pairs and D-192 P2 consistency review)

- **Operator's words:** "The pair review. the usability is not good enough. I want to see the two segments together. not scroll/go back and forth between the pairs."
- **Decided:**
  1. **Both paired segments visible together:** Whenever a review page or product overlay compares two distant segments (e.g., cross-section consistency pairs in `D-192` P2 or cross-section repetition pairs), the margin bubble beside the highlighted segment must display **both paired segments together** (the full paired segment text with its section heading + brief surrounding context if needed, right next to the highlighted passage) so the reviewer never has to scroll back and forth across sections to compare them.
  2. **Rebuild `d192-consistency-r313`:** Rebuild `D-192` P2's review page (`service/review_consistency.py` -> `d192-consistency-r313-v2`) with both paired segments shown together in the margin bubble (keeping objective, non-directive labels per D-197) and surface to loop-manager for browser check before asking the operator to review.
- **Overturn:** the operator only.

## D-199 — Paired cross-section reviews must use a proper side-by-side layout with full segment context and in-place highlights (2026-12-25, operator ruling via loop-manager; supersedes D-198's bubble-quote layout for cross-section pairs under D-080 and D-197)

- **Operator's words:** "The sentence in bubble is not sufficient. on the reviewserver there is the comparison template, should use some proper side by side review which has the whole segment with highligh so that there is enough context"
- **Decided:**
  1. **Side-by-side full-segment context:** A single sentence quoted inside a margin bubble does not provide enough context for cross-section pair review. Paired cross-section reviews (`D-192` P2 consistency and future paired comparisons) must use a proper **side-by-side** layout built from the shared `reviewserver` templates (`/work/reviewserver/templates/diff-review/` or `/work/reviewserver/templates/compare/` — read the template's `README.md` first and generate only its JSON without forking, per `D-080`), showing the **full surrounding paragraph/section segment** on both left and right columns with the matched/conflicting sentence highlighted in place on each side.
  2. **Rebuild `d192-consistency-r313` as `v3`:** Rebuild `D-192` P2's consistency review (`service/review_consistency.py` -> `d192-consistency-r313-v3`) on the shared side-by-side comparison template with full surrounding segments highlighted on both sides (keeping strictly objective, non-directive labels per `D-197`), Chromium-verified, and surfaced to loop-manager for browser check before asking the operator to review.
- **Overturn:** the operator only.

## D-200 — Stop micro-pilot churn, cap concurrent lanes to 3, shift burning mode to Stage-1 Workbench UI (`todo-05`/`todo-06`), unblock `D-199` v3, and refresh `LP-18` (2026-12-26, operator ruling via loop-manager; amends D-050/D-056 and sharpens D-191 burning mode under D-122, D-197, D-199)

- **Operator's words:** "As recommended" (accepting the loop-manager's 3-point steering recommendation after `55` overnight pilot PRs left `docs/todo.md` done count unchanged at `271/542` with `11` simultaneous carried lanes).
- **Decided:**
  1. **Stop micro-pilot churn & cap active carried lanes to 3:** Drain currently running lanes (`A800`–`A810`) cleanly without halting them, and stop launching new exploratory `*-pilot` or `*-scale-bench` lanes on already-partial or deferred rows (`RG-*`, `TP-01`, `G-02`, `VF-*` micro-calibrations) unless strictly blocking Stage-1 workbench delivery or `D-192`. Keep at most **3 active carried lanes** at a time so the shared `gq cpu:8` queue stays healthy.
  2. **Amend `D-050`/`D-056` — Stage-1 Workbench UI (`todo-05` + `todo-06`) is now primary burning-mode track:** Now that `G-03` and `G-04` are `passed` and the live loopback server (`BGE-M3` + ONNX distilled classifier + `D-194` objective repetition + `D-192` P1/P2) runs at `< 100 ms` e2e (`PR #1877`), editor and visualization lanes (`todo-05-visualization.md` `OV-*` overlays/legend/inspector with `D-197` non-directive labels & `D-198` paired segments, and `todo-06-editor.md` `AP-01` app shell wired to the live server) may run as the **primary** track without requiring an active analysis lane alongside them. Focus on actually closing open `[ ]` rows in `docs/todo.md`.
  3. **Unblock `D-199` (`d192-consistency-r313-v3`):** `/work/reviewserver/templates/diff-review/` already exists on disk (read `/work/reviewserver/templates/diff-review/README.md`, generate JSON only without forking per `D-080`). Do not wait on a non-existent `D-199-template` item; build `d192-consistency-r313-v3` showing full surrounding segments side-by-side and surface to loop-manager for browser check.
  4. **Refresh `LP-18` dev-log (`D-122`):** Catch `embed-write-log` up from `D-198` to the current state (`D-200` and the `< 100 ms` live stack wins) and keep it current on milestones.
- **Overturn:** the operator only.

## D-201 — Train a clean public-only Hugging Face checkpoint (`ModernBERT-large` 9-head move & mark tagger) strictly on open-license arXiv + Gutenberg papers with an unbiased model card (2026-12-26, operator ruling via loop-manager; runs on RTX 3090s alongside D-200 Stage-1 UI within the `<= 3` lane cap; under D-161, D-196, D-197, D-200, I9)

- **Operator's words:** `"train a public-only HF checkpoint strictly on open-license arXiv + Gutenberg papers (easy to do on your 3090s)." we shall do this`
- **Decided:**
  1. **Zero private data (strict isolation):** Train, calibrate, and evaluate the public release checkpoint **strictly on open-license public documents** (arXiv + Gutenberg). Zero private Discovery, zero `test_half`, zero `MV-33` documents, and zero private paths, document IDs, or private manifests may enter the training set, weights, config, or packaged output (`0` privacy/secret hits verified before packaging).
  2. **Model & recipe (`D-161` / `MV-135`):** Train the section-aware 9-head `ModernBERT-large` move & mark tagger (`8` roles in wording M + `8` trained marks) distilled from dual local reader agreement (`gemma-26b` + `qwen3.8-27b-hq` under `D-196` plain `gq` claims + `scripts/llm_unload.py`, `$0.00` USD cloud spend), with a disjoint open-license held-out test split, temperature calibration, and role confidence cutoff. Keep `DS-03` (`BGE-M3` → ONNX MLP, `F1 0.44`) internal rather than publishing it as a flagship HF model.
  3. **Unbiased Hugging Face package (local only — never auto-push):** Export a self-contained local HF release directory (weights, config, tokenizer/serve loader, minimal inference example, and a thorough, unbiased `README.md` model card disclosing dual local LLM-consensus provenance, zero human ground truth, exact public train/eval metrics & splits, non-directive objective intent per `D-197`, and known failure modes/calibration caveats). **Licensing (operator ruling, 2026-12-26):** keep `gemma-26b` + `qwen3.8-27b-hq` and bundle the Gemma attribution `NOTICE`, Gemma Terms of Use, and Prohibited Use Policy in the HF release directory (with HF YAML `license: other` / `gemma`, not plain `apache-2.0`, alongside `ModernBERT-large` Apache-2.0 and `Qwen` attribution). Hand off the verified local package to the operator for review and upload.
  4. **Scheduling (`D-200` compliance):** Respect the `<= 3` active carried lanes cap — run as a single GPU lane on the idle RTX 3090s beside the `D-200` Stage-1 Workbench UI (`todo-05`/`todo-06`) CPU lanes once `A800`–`A810` drain.
- **Overturn:** the operator only.

## D-202 — Apache-2.0-first teacher selection for the D-201 public-only HF checkpoint (`qwen3.8-27b-hq` + single-3090 Apache-2.0 partner; Gemma + NOTICE fallback) (2026-12-26, operator ruling via loop-manager; amends D-201 items 2–3)

- **Operator's words:** "gpt oss will probably not fit parallel neither deepseek. But we can choose whatever is recmmneded." / "Yes lets consider this as plan" / "and priority now. Need to get model released day after tomorrow."
- **Decided:**
  1. **Apache-2.0-first quick teacher screen (single-3090 parallelizable models only):** Before committing the full public-only `D-201` labelling pass, run a small open-license public agreement screen pairing **`qwen3.8-27b-hq`** (Apache-2.0) with single-3090 Apache-2.0 partners (**`ministral-3-14b`** and **`granite-4.1-30b`**; skip multi-card models such as `gpt-oss-120b` / `deepseek-v4-flash` that do not fit parallel on single 3090s).
  2. **Pure Apache-2.0 release if bar clears:** If either Apache-2.0 pair clears the teacher-agreement bar (`role κ >= 0.55` and valid parse/repeat checks on `D-161`), use the higher-agreement Apache-2.0 pair to label the public corpus and package the HF release under **pure `apache-2.0`** (with `ModernBERT-large`, `Qwen`, and partner attribution).
  3. **Gemma fallback only if neither Apache-2.0 pair clears:** If neither single-3090 Apache-2.0 pair clears the bar, fall back to `gemma-26b` + `qwen3.8-27b-hq` and bundle the Gemma attribution `NOTICE`, Terms of Use, and Prohibited Use Policy (`license: other` / `gemma`) per `D-201`.
  4. **P0 top priority & target deadline (`2026-12-28`):** The `D-201`/`D-202` public-only `ModernBERT-large` 9-head Hugging Face release package (teacher screen → open-license labelling → training & calibration → disjoint public held-out evaluation → local HF package + unbiased `README.md` model card, zero private data/IDs/paths) is now **#1 P0 priority** ahead of `D-200` Stage-1 UI (`todo-05`/`todo-06`) and `D-199` v3. Start the `D-202` screen immediately on the idle RTX 3090s and keep both 3090s focused on this release pipeline until the verified local HF package is ready for operator upload by **2026-12-28**.
- **Overturn:** the operator only.

## D-203 — Static scroll-folding model showcase webpage on `reviewserver` (`embed-write-demo`) illustrating roles & marks on public sample text (2026-12-26, operator ruling via loop-manager; static CPU lane alongside D-201/D-202 P0 HF release; under D-197, D-200, I8, I9)

- **Operator's words:** "I want to host a webpage on reviewserver which illustrates how the model works on a sample text. The marks/roles should fold into the text while the text is scrolled."
- **Decided:**
  1. **Static showcase page (`output/showcase/` → `/work/reviewserver/bin/review link embed-write-demo`):** Build a self-contained static HTML/CSS/JS showcase page in the `reviewserver` design family (Inter font, clean paper column, 52 px top bar, light/dark toggle) with **zero private corpus text** — using an open-license public sample text (arXiv paper excerpt) scored by our 9-head `ModernBERT-large` bundle (initially from stored public OOD-01 predictions, and refreshable from the `D-201`/`D-202` public-only HF checkpoint once trained).
  2. **Scroll-folding marks & roles UX:** As the reader scrolls down the running prose, sentences entering the active reading band smoothly **fold/unfold** their detected **rhetorical role** (shown above confidence cutoff `tau`, with a quiet below-cutoff / slow-layer-triage indicator otherwise) and **objective discourse marks** (`hedged`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`, `states_own_conclusion`) **directly into the text** (smooth scroll-linked / `IntersectionObserver` CSS transition, folding cleanly back into uninterrupted prose as you scroll past). Include a quiet top-bar mode switch (*Fold on scroll* / *Expand all* / *Clean text*) and role/mark filter chips.
  3. **Non-directive & honest provenance (`D-197`, `I8`):** Strictly descriptive, non-directive labels (no quality scores, no edit instructions), with an honest `subtitle`/`meta` provenance line (LLM-consensus distilled, public open-license text, calibrated cutoff).
  4. **Scheduling (`D-200`/`D-202` compliant):** Pure CPU/static build (`$0`, zero GPU) running as one small lane alongside the `D-201`/`D-202` RTX 3090 HF release pipeline (never delaying `D-201`/`D-202`), Chromium-verified at desktop & mobile (`1440x900`, `390x844`), and surfaced to loop-manager for browser check & `review link embed-write-demo`.
- **Overturn:** the operator only.

## D-204 — Dual-GPU local `gpt-oss-120b` (Apache-2.0) teacher upgrade for the `D-201` public-only HF checkpoint, keeping `A814` Gemma+Qwen labels as instant `2026-12-28` fallback (2026-12-26, operator ruling via loop-manager; refines D-201/D-202)

- **Operator's words:** "Can we apply better models to achieve higher result?" / "Cloud is authorized. Or dual gpu"
- **Why dual-GPU local `gpt-oss-120b` (Apache-2.0) is chosen over cloud API for public HF training weights:**
  - Zero cloud-API distillation TOS ambiguity, `$0.00` USD cost, and **pure `apache-2.0`** HF licensing when paired with `A814`'s already-running `qwen3.8-27b-hq` (Apache-2.0) labels — while keeping `A814`'s `gemma-26b` + `qwen3.8-27b-hq` labels intact on disk so the `2026-12-28` deadline is never at risk.
- **Decided:**
  1. **Do NOT halt `R313/A814`:** Let `A814` finish `qwen3.8-27b-hq` on `public-mv127` and save both `gemma-26b` and `qwen3.8-27b-hq` public labels cleanly.
  2. **Quick dual-GPU `gpt-oss-120b` screen (immediately after `A814`):** Run a bounded dual-GPU `llm=gpt-oss-120b` (`D-196` plain claim + `scripts/llm_unload.py`) speed & agreement probe against `A814`'s saved `qwen3.8-27b-hq` labels on the public screen slice (strictly open-license public text, zero private data).
  3. **Promote to pure Apache-2.0 if it clears quality & schedule:** If `gpt-oss-120b` + `qwen3.8-27b-hq` passes validity, clears `role κ >= 0.55` (and matches or improves over `gemma-26b`), **and** its full public-set runtime fits comfortably inside the **`2026-12-28`** deadline (leaving time for `ModernBERT-large` training, calibration, held-out eval, and HF packaging), run `gpt-oss-120b` on the full public training set, train the `ModernBERT-large` 9-head checkpoint on **`gpt-oss-120b` + `qwen3.8-27b-hq`** consensus, and package under **pure `apache-2.0`**.
  4. **Instant fallback to guarantee `2026-12-28`:** If `gpt-oss-120b` is too slow for the deadline or fails validity/agreement, immediately train & package `ModernBERT-large` from `A814`'s already-saved `gemma-26b` + `qwen3.8-27b-hq` labels (bundled with Gemma `NOTICE`/Terms per `D-201`).
- **Overturn:** the operator only.

## D-205 — `embed-write-demo` must overlay the original arXiv paper PDF as-is with non-reflowing color highlights and left/right side-margin labels (2026-12-26, operator ruling via loop-manager; amends D-203)

- **Operator's words:** "The demo renders O.K. But the lables should not be in text. The overlay should use color and labels on the side, so the text itself doesnt re-arrange." / "both sides can be used" / "And if we are using and arxiv paper, then we are not overlaying the original paper itself. We should not copy text from the original paper" / "No. can we use the origina paper as is and add the category overlay on to it?"
- **Decided:**
  1. **Render the original paper as-is (do NOT copy/re-typeset its text):** Display an open-license (CC-BY) arXiv paper **as-is** in its authentic original PDF layout (rendered via PDF.js canvas or high-DPI page renders of the original PDF, preserving all original typography, columns, figures, tables, and equations untouched) rather than copying/extracting the paper's prose into a rebuilt HTML article. The overlay data JSON stores **only** page numbers, sentence bounding-box coordinates (`x0, y0, x1, y1` mapped with PyMuPDF `fitz`), rhetorical role, confidence, and discourse marks — no copied paper prose.
  2. **Zero text reflow + color overlay directly on the paper:** Draw only subtle, semi-transparent role-colored highlight overlays directly over the corresponding sentence bounding boxes on the rendered PDF pages, smoothly fading in as sentences enter the active reading band on scroll (or across the whole paper in *Show all* mode; completely hidden in *Clean paper* mode). Because the original paper renders as-is, layout reflow is strictly **0 px**.
  3. **Both side margins (left & right) for labels:** Place the **rhetorical role** labels (above `tau`, or quiet below-cutoff indicator) in one side margin (e.g. left) and the **objective discourse marks** in the other side margin (e.g. right), aligned vertically beside the highlighted sentence on the page (with subtle connector ticks/lines if helpful and non-overlapping collision spacing), fading/folding in smoothly on scroll.
  4. **Keep `D-197` invariants & browser verification:** Strictly objective, non-directive labels (`D-197`, `I8`), role/mark filter chips, honest attribution/CC-BY link to the original arXiv paper and provenance note (LLM-consensus distilled `ModernBERT-large` 9-head model, refreshable from the `D-201`/`D-204` public HF checkpoint), Chromium-verified at desktop & mobile (`1440x900`, `390x844`), then surfaced to loop-manager for browser check and republished to `embed-write-demo`.
  5. **Scheduling (`D-200`/`D-202`):** Pure CPU/static lane (`$0`, zero GPU); never delays the P0 `D-201`/`D-204` RTX 3090 public HF release pipeline.
- **Overturn:** the operator only.

## D-206 — Two bounded advisory `gemini-4-carbon-high` design runs: (1) pre-training HF recipe after `A818`, (2) post-release live fast-path & `D-192` contract (2026-12-26, operator ruling via loop-manager; under D-128, D-201, D-204)

- **Operator's words:** "Would we benefit from carbon review-evaluate-plan runs related to any details? Are we ambitious enough with targets?" / "Yes, lets do the carbon advisory runs then"
- **1-line keystone justification (operator model-selection rule):** Both calls sit at major architecture/training-recipe inflection points where a suboptimal choice would waste GPU training hours or cap the accuracy/value of the public HF release and live workbench.
- **Decided:**
  1. **Advisory Run #1 (immediately after `R313/A814` + `R313/A818` return, BEFORE launching `ModernBERT-large` training):** Run **one bounded, advisory-only** `gemini-4-carbon-high` review-evaluate-plan pass on the observed `A814` + `A818` (`gpt-oss-120b` vs `qwen3.8-27b-hq` vs `gemma-26b`) results to produce the optimal training, calibration, and HF packaging plan within the **`2026-12-28`** deadline:
     - Teacher & distillation objective (pure `apache-2.0` `gpt-oss-120b` + `qwen3.8-27b-hq` vs `gemma_fallback`, soft/disagreement-weighted targets vs hard intersection, rare-role/mark calibration including `states_own_conclusion`).
     - Input context architecture (evaluating full-paragraph/section context inside `ModernBERT-large`'s 8K window with sentence span pooling vs narrow window to push beyond `κ = 0.75` toward **`role κ >= 0.80`** and higher accepted coverage at **`<= 5%` error**).
     - Public-only OOD evaluation protocol, 1-line Python/ONNX inference ergonomics, and unbiased HF `README.md` model card design.
     - **Advisory only:** `carbon-high` outputs the design/plan artifact; default-model (`gemini-4-neon-medium`) lanes implement, train, verify, and package it.
  2. **Advisory Run #2 (immediately after the `2026-12-28` public HF package is verified):** Run **one bounded, advisory-only** `gemini-4-carbon-high` architecture review on:
     - Retiring or demoting the `DS-03` ONNX MLP (`F1 = 0.4369`) in favor of a quantized `ModernBERT-large` (`INT8`/ONNX, targeting `< 25–35 ms` p95 on 3090) as the primary live workbench fast-path.
     - Locking the non-directive (`D-197`, `I8`) API/UX contract for the four `D-192` signals (conciseness/repetition, move-budget pacing, cross-section consistency, source coverage) serving both human and LLM writers.
  3. **Guardrails:** Routine planning, PR reviews, UI wiring, bug fixes, and `D-205` PDF overlay stay on Neon (`gemini-4-neon-medium`). Neither advisory call may slip the **`2026-12-28`** HF release target.
- **Overturn:** the operator only.

## D-207 — Polish `embed-write-demo` PDF overlay: compact header, full-paper coverage (fix blank Page 3), permissive demo cutoff, and column-side role+mark margins (2026-12-26, operator ruling via loop-manager; refines D-205)

- **Operator's words:** "The demo looks beautiful. but couple thins to improve: 1. This needs to be shortened / cleaned up, too much bloat. ... 2. There is one page which is not overlaid, probably a bug. 3. For the demo we should reduce / remove the cutoff and overlay more content will look better. Can we adjust / do it for the purpose of the demo? 4. I think as the paper is written in two columns we should show the rhetorical role and discourse marks of each column on it's own side, and use some stylistic means to differentiate the two."
- **Observed diagnosis (`output/showcase/showcase-data.json`):** `annotations` by page was `[(1, 18), (2, 30), (4, 12), (5, 11), (6, 12)]` — **Page 3 had 0 annotations** because the builder reused only an 84-sentence sampled OOD-01 subset instead of scoring all body prose sentences of the 7-page PDF.
- **Decided:**
  1. **Compact, bloat-free header:** Replace the verbose 8-row internal-jargon metadata card above the paper with a clean, short header: paper title, a single attribution line (`arXiv:2612.21702v2 · CC BY 4.0`, link), and a 1-line plain-English note explaining the scroll overlay. Move technical provenance/calibration details (`tau`, `T`, model provenance) behind a small, collapsed `Details` toggle/popover — no internal decision/gate IDs (`D-201`, `G-04`, `D-197`, `I8`, `expert_count`) cluttering the visible hero card.
  2. **Full-paper prose coverage (fix blank Page 3):** Extract and score **all body prose sentences** across every body page of `arXiv:2612.21702v2` (pages 1–6+, skipping only bibliography/equations/figure-only blocks) using our `ModernBERT-large` 9-head checkpoint (preferring the newly trained `D-201`/`D-206` public HF checkpoint once `A824` lands) so **every body page has continuous, dense overlays** and zero body pages are skipped. Verify per-page annotation counts > 0 for every body page in tests.
  3. **Permissive demo cutoff (show richer overlay by default):** For the demo showcase, remove or sharply lower the strict `tau = 0.7302` display cutoff by default (show the top predicted rhetorical role across body sentences, e.g. `p >= 0.35` or unthresholded with softer visual tint for lower-confidence sentences, and discourse marks at a permissive demo threshold such as `p >= 0.45`–`0.50`) so the paper looks richly annotated. Optionally include a quiet top-bar toggle (`Demo overlay` vs `High-confidence only (tau)`) so calibration honesty is preserved without making the default demo sparse.
  4. **Column-side margins with clear visual differentiation (two-column paper):** Assign each sentence to the **left margin** if it sits in the left column (`anchor_x` in left half of page, plus full-width abstract/opening if preferred) and to the **right margin** if it sits in the right column. Render **both** its **Rhetorical Role** and **Discourse Marks** together on its own column's side, clearly differentiated stylistically (e.g., solid role-colored pill/bar with bold label for **Rhetorical Role**, paired with lighter outlined/muted mono/caps micro-tags for **Discourse Marks**), with collision-free vertical spacing and zero text reflow.
  5. **Browser verification & scheduling (`D-200`/`D-202`):** Chromium-verify across desktop (`1440×900`, including scrolled views of Page 1 and Page 3 to confirm no blank body pages and clean two-column margins) and mobile (`390×844`), then surface to loop-manager to inspect and confirm live at `https://embed-write-demo.review.lan.tuomovendelin.fi/`. Never delays P0 `D-201`/`D-206` RTX 3090 HF training/packaging (`A824`/`A825`).
- **Overturn:** the operator only.

## D-208 — Add a collapsible `Legend` toggle to `embed-write-demo` describing each rhetorical role and discourse mark (2026-12-26, operator ruling via loop-manager; refines D-207)

- **Operator's words:** "I think the marks and roles need to be described / there needs to be a legend toggle which describes what each means"
- **Decided:**
  1. **`Legend` toggle in the top bar:** Add a compact **`Legend`** toggle button in the `embed-write-demo` top bar (beside `Filters` and `Dark`, collapsed by default so the hero stays clean per `D-207`).
  2. **Clear, concise, non-directive descriptions (`D-197`, `I8`):** Opening `Legend` displays a clean, scannable panel (popover/drawer or collapsible tray that does not reflow the PDF pages) with two sections:
     - **Rhetorical Roles** (matching each role's color pill): 1-line plain-English description of what each role means (`Background`, `Gap`, `Method`, `Mechanism`, `Finding`, `Implication`, `Limitation`, etc.), plus a 1-line visual key explaining solid pill (`>= tau` high confidence) vs outlined/tinted pill (moderate confidence in `Demo overlay` mode).
     - **Discourse Marks** (matching each mark's dashed micro-tag): 1-line plain-English description of what each objective mark means (`hedged`, `cites source`, `quantified`, `evaluative`, `comparative`, `causal`, `signposting`, `own conclusion`).
  3. **Zero jargon, zero reflow, Chromium-verified:** Keep all descriptions plain-English and strictly descriptive (no internal gate/decision IDs, no edit instructions), verify `Legend` open/close in Chromium (desktop `1440×900` and mobile `390×844`, light & dark mode), and bundle cleanly with the `D-201`/`D-206` public HF checkpoint re-score of `embed-write-demo` (pure CPU, never delaying `A824`/`A825`).
- **Overturn:** the operator only.

## D-209 — Claim `gpu.a2000:6GB` (or `gpu.a2000:1`) for `< 10 GB` GPU jobs; reserve `gpu.3090` for `> 10 GB` training or explicit 3090 benchmarks (2026-12-27, lean tooling ruling via loop-manager; refines D-069, D-102, D-196)

- **Observed telemetry (`gq.db`, 7d):** `embed-write` caused `544 min/wk` of RTX 3090 vLLM/llama-swap model-eviction cold-boot tax by claiming whole `gpu.3090:1` (`24 GB`) for sub-10 GB workloads: `analysis.live_*` (`1.3–4.7 GB`, `4.8%` util), `service.live_analysis_server` (`2.9 GB`), and `node`/shell runs (`3.2–3.9 GB`). Only `d206_public_modernbert_train` (`11.6 GB`) actually needed `> 11 GB`.
- **Decided:**
  1. **Default to A2000 for `< 10 GB` GPU jobs:** All `embed-write` live/pilot/bench/service/inference GPU jobs whose peak VRAM is `< 10 GB` (`analysis.live_*`, `service.live_analysis_server`, `ModernBertFastPathScorer` / `BGE-M3` / NLI inference, E2E browser/node runs) must claim `gpu.a2000:6GB` (or `gpu.a2000:1` if `6–10 GB`) instead of `gpu.3090:1`.
  2. **Reserve `gpu.3090` strictly for `> 10 GB` training or explicit 3090 benchmarks:** Claim `gpu.3090:1` only when peak VRAM exceeds `10 GB` (e.g. `ModernBERT-large` fine-tuning) or when measuring an explicit RTX 3090 latency/throughput target (and note the reason in one line in the assignment).
- **Overturn:** the operator only.

## D-210 — Enforce `D-200` priority order: Stage-1 Workbench app-shell & closing wired `[ ]` rows first; keep valuable backlog items intact but defer exploratory pilots/ablations/replays (2026-12-27, operator ruling via loop-manager; enforces D-200 under D-191, D-209)

- **Operator's words:** "As recommended. do not remove actually valuable things from backlog, just prioritize accordingly"
- **Observed trigger:** `15+` consecutive `*-pilot` / `*-ablation` / `*-replay` / `*-sweep` PRs (`PR #1938`–`#1957`) ran while `docs/todo-*.md` stayed stuck at `416/646` for 11+ hours with zero new `[x]` closures despite `AP-03`/`AP-04`/`AP-05`/`LY-01` already being wired.
- **Decided:**
  1. **Do NOT remove valuable items from the backlog:** Keep all valuable analysis/research rows (`RG-*`, `EX-*`, `VF-*`, `GE-*`, `SP-*`, `AD-*`, `DS-*`, Stage-2 `D-192` source-coverage) intact in `docs/todo*.md`; only enforce strict **execution priority**.
  2. **Priority #1 — Close wired Stage-1 rows & ship usable end-to-end Workbench (`todo-05` + `todo-06`):**
     - Audit and tick `[x]` on already-wired, verified Stage-1 rows (`AP-03`, `AP-04`, `AP-05`, `LY-01`, `OV-*`, `IN-*`, `DE-*`) where acceptance & live/Chromium evidence already exists.
     - Prioritize remaining open `[ ]` rows needed for a **usable end-to-end Stage-1 Workbench** (open/edit/save real documents with live `ModernBERT-large` + `BGE-M3` + `stw.signal/v2` overlays, inspector, settings, and debug panel in the app shell), plus keeping `LP-18` (`embed-write-log`) current.
  3. **Defer exploratory pilots/ablations/replays/sweeps while Stage-1 Workbench has runnable `[ ]` rows:** Let currently running `R313/A865` and `R313/A866` finish cleanly, then do **not** launch new `*-pilot`, `*-ablation`, `*-replay`, or `*-sweep` lanes on partial/deferred rows (`RG-*`, `EX-*`, `VF-*`, `GE-*`, `SP-*`, `AD-*`, `DS-*`) unless strictly blocking Stage-1 Workbench delivery. Resume those backlog rows once Stage-1 Workbench is usable end-to-end.
  4. **Keep `D-200` (`<= 3` concurrent lanes) and `D-209` (`gpu.a2000:6GB` for `< 10 GB` GPU jobs).**
- **Overturn:** the operator only.

## D-211 — Adopt `Gemini Carbon (High)` M1–M4 Stage-1 Real-Manuscript Unblock & Stage-2 Epistemic Roadmap; close stale `PR #922`, defer `PR #1825` (2026-12-28, operator ruling via loop-manager; under D-170, D-191, D-194, D-197, D-199, D-200, D-209, D-210)

- **Operator's words:** "approve M1–M4" (accepting the bounded advisory `Gemini Carbon (High)` review-evaluate-plan memo produced on 2026-12-27; 1-line keystone justification: Stage-1 Workbench is ~95% complete at 472/646, so locking Stage-1 real-manuscript unblocks and Stage-2 dyadic epistemic framing prevents wasted GPU/hardening churn).
- **Decided (execute in strict M1 -> M2 -> M3 -> M4 order on Neon lanes, `<= 3` cap `D-200`, `gpu.a2000:6GB` for `< 10 GB` GPU jobs `D-209`; stop speculative `PT-*/RG-*` hardening polish while M1–M4 rows remain open):**
  1. **M1 — Stage-1 Real-Manuscript Unblock (Immediate P0):**
     - Ship CVD/WCAG-validated `examples/genres/d161-academic.json` (the 8 frozen `D-161` roles emitted by `ModernBERT-large`, light/dark) as `workbench_launcher` default genre so real roles render with color instead of transparent/`other`.
     - Add explicit opt-in `--preset stage1-live` (keeping `SF-04` default-OFF when omitted) + active-flags UI notice so users never hit a silent blank screen.
     - Add passthrough inline HTML (`<br>`, `<sup>`, `<sub>`) and GFM strikethrough (`~~x~~`) in `docmodel` so real academic/MinerU `.md` manuscripts open editable (not read-only).
     - *Acceptance:* Chromium E2E on `gpu.a2000:6GB` (`< 5.3 GB` VRAM) on an unedited public arXiv `.md`: `editable=true`, `> 0` colored `D-161` role overlays + 8-role `IN-05` dropdown, 1-paragraph save diff, `0` `I3`/`I6`/`I8`/`D-197`/`I9` violations.
  2. **M2 — Live Source-Pack & `D-192` P3 Source-Coverage UI + LLM Context Export (`gpu.a2000:6GB`):**
     - Add opt-in `--sources <path>` to `workbench_launcher` / `live_analysis_server` / `editor/demo/`; run co-resident `BGE-M3` + `ModernBERT-large` + async `DeBERTa-NLI` (`< 5 GB` VRAM on A2000) partitioning attached sources into `addressed` / `partial` / `unaddressed_source_item` + `SP-04` numeric diff, with `D-199` side-by-side highlights, `"Mark intentional"` (`RD-03`), and `format_signals_for_llm_context` JSON export.
     - **Epistemic guardrail:** Never flag prose assertions as "unsupported" when no source pack is attached (`G-05` analogue); never judge intentionality (`D-194`, `D-197`).
     - *Acceptance:* 40-doc public OOD source-pack suite on `gpu.a2000:6GB`: paraphrase-vs-omission AUROC `>= 0.95`, `SP-04` numeric mismatch recall `100%`, warm `/v1/batch` fast-path p95 `< 100 ms`, Chromium `4/4` light/dark `0` errors.
  3. **M3 — Cross-Section & Scope-Shift Cascade (`D-192` P2 + `SP-03` NLI->LLM; `gpu.a2000:6GB` + plain `llm=`):**
     - Wire opt-in `LY-02` async slow-cascade escalating *only* neutral/borderline (`~20–25%`) high-similarity `states_own_conclusion`/`report_finding_or_observation` pairs to cross-family `$GQ_MODEL` (`D-196` + `scripts/llm_unload.py`) to catch scope/causal/qualifier conflicts (`some -> all`), plus one 15-pair `D-199` side-by-side operator touchpoint.
     - *Acceptance:* 4-perturbation public benchmark (`generator != verifier`): contradiction recall `>= 0.90`, entailed-paraphrase FP `<= 0.05`, unperturbed clean-doc volume `<= 1.0` pair/doc.
  4. **M4 — On-Request Diff-First Proposals (`UX-01..03` + `VF-01..09` + `EL-02`; `gpu.a2000:6GB` + plain `llm=`):**
     - Prepare re-scoped `G-02`/`G-08` via cross-family multi-LLM consensus (`D-170`) + one 20-pair `D-199` operator touchpoint (`[H]` verdict before default-ON per `I6`).
     - Wire opt-in selection-only `Mod+Shift+P` (`UX-03`) -> `$GQ_MODEL` streaming (`GE-05`) conditioned on `EX-01` 128-dim PCA exemplars + `stw.signal/v2` evidence context -> A2000 `VF-01..08` verification panel (`0.990` BGE-M3 dedup, `contra_veto` `VF-02`, zero aggregate `I8`) -> word-diff (`UX-01`/`02`) + `EL-02` `I7` log.
     - Keep `AD-*`/`FT-*` auto-drafting deferred in backlog until real `EL-*` edit-log pairs accumulate.
     - *Acceptance:* Cross-family blind eval (`C` vs `A`): `VF-03` number/citation preservation `>= 98%`, `VF-02` altered-meaning veto recall `>= 90%`, `VF-01` move-preservation lift `>= +10 pp`, `100%` `I7` provenance logging in Chromium E2E.
  5. **Housekeeping:** Close stale `PR #922` (obsolete pre-`D-161`/`D-170`/`D-197` legacy `G-02` proposal, superseded by M4); defer `PR #1825` (`LP-29` procedure ablation).
- **Overturn:** the operator only.

## D-212 — Section 2 workflow ruling: wire `usage_url` to `gq.db:cloud_usage`, prefer fewer larger self-verifying lanes, and prefer cross-model review (2026-12-28, operator-authorized workflow ruling via loop-manager; under D-069, D-200, D-211)

- **Operator-authorized ruling (coordinated from `/work`):**
  1. **Cloud usage telemetry (`gq.db:cloud_usage`):** Add `usage_url = "http://127.0.0.1:8800/usage/cloud"` under `[supervisor]` in `.agent/config.toml` and wire a non-blocking fire-and-forget POST in `scripts/round_supervisor.py` at round completion (`complete()`) — preserving our customized 87 KB `round_supervisor.py` intact (never overwriting with `--shim`).
  2. **Fewer, larger self-verifying lane units:** Prefer bundling cohesive changes into fewer, larger self-verifying lane units (e.g., an entire milestone slice or cohesive component + tests + browser check) over tiny micro-PRs to reduce reconcile ceremony, merge overhead, and `gq` queue churn.
  3. **Cross-model review where configured:** In `review-round`, prefer a cross-model reviewer where configured and available (without violating the Claude Fable rule or blocking on unavailable runners).
- **Overturn:** the operator only.

## D-213 — Never use a version-diff (`old -> new` strikethrough) template to compare two different sections; drop broken M3 touchpoint page (2026-12-28, operator ruling via loop-manager; refines D-079, D-080, D-199, D-211)

- **Operator's words:** "Why is the introduction striked over" / "I will not review this. I think we need to correct something. this kind of review should not land the premise is broken"
- **Root cause:** `d211-m3-touchpoint` used the version-diff template (`diff-review`) to compare two different sections of a paper (Introduction as `old` vs Conclusion as `new`). In default inline mode, the entire Introduction paragraph rendered struck-through as "deleted" and replaced by the Conclusion sentence — a broken UX premise for comparing two peer passages, and loop-manager failed to reject it at the browser gate before surfacing it.
- **Decided:**
  1. **Peer passages != version diffs:** Never put two different sections/passages (cross-section conflicts, repetition pairs, source-vs-draft pairs) into a version-diff (`old -> new` strikethrough) layout. Reserve `diff-review` strictly for **actual before/after edits of the same text** (e.g. M4 proposal rewrites). Any future cross-section/peer review must open **by default** in a clean side-by-side peer view (no deletion strikethrough), highlighting only the two compared sentences in their full paragraphs and stating the exact question upfront.
  2. **Hardened `D-079`/`D-080` visual gate:** A review page must be visually inspected and judged for **first-load comprehension and premise validity** (not just HTTP 200 / no JS errors) before surfacing to the operator; pages with broken visual premises must be rejected and unlinked before the operator is ever asked.
  3. **Drop M3 touchpoint (`d211-m3-touchpoint` unlinked):** Do not block `D-211` M4b-ui or `v1.0` Workbench release on rebuilding the M3 touchpoint page; M3's automated benchmark (`0.0` FP, `< 1` flag/doc) stands.
- **Overturn:** the operator only.

## D-214 — Unpark loop for two cohesive `v1.0` lanes: (1) zero-shot eval of `v1` HF model on 4 license-clean human benchmarks, (2) `v1.0` Workbench release prep; defer `v2.0` pure-Apache-2.0 teachers until added to `llama-swap` (2026-12-28, operator ruling via loop-manager; under D-200, D-201, D-209, D-211, D-212)

- **Operator's words:** "As recommended" / "Then lets commit, this is good approach. option 1" (following external research report in `input/research/v2.0 Discourse Classifier_ Open Evaluation Corpora and Apache-2.0_MIT Teacher LLMs for 2x RTX 3090.md`).
- **Decided (execute as two cohesive `D-212` lanes within `<= 3` `D-200` cap; `gpu.a2000:6GB` per `D-209`; never auto-push to Hugging Face or push git tags):**
  1. **Lane 1 — Zero-shot external human-annotated benchmark eval of `v1` HF model (`gpu.a2000:6GB`):**
     - Evaluate the local packaged `v1` checkpoint (`/work/embed-write/output/hf-rhetorical-moves-v1/`, identical to live `kontitu/rhetorical-moves-modernbert-large`) zero-shot against the **4 license-clean redistributable human-annotated benchmarks** identified in `input/research/`:
       - **Roles:** `MuLMS-AZ` (`timo-pierre-schrader/MuLMS`, CC BY-SA 4.0) and `CSAbstruct` (`allenai/csabstruct`, Apache-2.0) using explicit, frozen many-to-one label mappings in code; score mapped classes honestly and report unmapped `D-161` roles as `"not evaluable"`.
       - **Marks:** `Pei & Jurgens 2021` (`Jiaxin-Pei/Certainty-in-Science-Communication`, MIT -> `hedged` & `quantified`) and `MSciNLI` human dev/test (`sadat2307/MSciNLI`, CC BY-SA 4.0 -> `comparative` & `causal`).
     - **Also score local-only published human-expert corpora (metrics only, zero redistribution):** Run `v1` locally on `ART/CoreSC` (full papers, 5+ roles + `states_own_conclusion`), `MultiCite` (`cites_source` with true negatives + `comparative`), `BioScope` (`hedged`), and `Yu 2019` (`causal`) where downloadable without registration walls; never commit or redistribute raw dataset text/labels (keep datasets gitignored under `output/` and report aggregate metrics + frozen mapping script only).
     - Write `docs/discovery/d214-human-benchmark-eval-v1-r313.md` with exact per-corpus metrics, 95% CIs, explicit mapping tables, and an honest disclosure that `evaluative` and `signposting` have no public human gold set, plus a proposed `README.md` addendum for operator review before any HF update.
  2. **Lane 2 — `v1.0` Workbench release prep (pure CPU):**
     - Update top-level `README.md` with a clean, verified `v1.0` quickstart (`service.workbench_launcher --profile gpu --preset stage1-live --report <paper.md>`, `--sources <dir>`, `Mod+Shift+P` proposals, and links to live `https://huggingface.co/kontitu/rhetorical-moves-modernbert-large` and `https://demos.tuomovendelin.fi/embed-write/`).
     - Audit and close `[x]` on completed `D-211` M1–M4 checkboxes in `docs/todo-*.md` (strictly where merged evidence exists), refresh `LP-18` (`embed-write-log`), and verify full offline gate + CI readiness for operator `v1.0` tagging.
  3. **Pure Apache-2.0 `v2.0` teachers (deferred until server setup):** Hold `v2.0` retraining (`Granite 4.2 30B` / `Seed-OSS-36B-Instruct` / `GLM-4.7-Flash` + compact integer-coded JSON schema) until the operator adds the chosen Apache-2.0/MIT model to `llama-swap`.
- **Overturn:** the operator only.

## D-215 — Add explicit opt-in `--ui-host` / `--allow-lan-host` flags for `reviewserver` LAN previews of the Stage-1 Workbench while preserving `I9` loopback-only default (2026-12-29, operator ruling via loop-manager; under I9, D-200, D-212)

- **Operator's words:** "Why cannot we host UI on reviewserver?" / "Yes, execute"
- **Decided:**
  1. **Preserve `I9` loopback-only default:** `service/live_analysis_server.py` remains strictly loopback-only (`127.0.0.1`). When no opt-in LAN flags are passed, `service/workbench_launcher.py` and `editor/demo/server.js` continue to bind `127.0.0.1` and reject non-loopback `Host` headers unchanged.
  2. **Explicit opt-in LAN preview flags (UI server only):**
     - Add `--allow-lan-host <hostname>` (repeatable or single exact hostname, e.g. `embed-write-v1.review.lan.tuomovendelin.fi`) and `--ui-host <host>` (allowing `0.0.0.0` **only** when `--allow-lan-host` is also explicitly passed) to `editor/demo/server.js` and pass-through in `service/workbench_launcher.py`.
     - In `editor/demo/server.js`'s DNS-rebinding guard (`checkHost`), allow the configured exact `allow-lan-host` hostname (with or without `:port` / reverse-proxy `Origin` matching `https://<hostname>` or `http://<hostname>`) **only** when explicitly opted in; continue rejecting all other `Host` / `Origin` values with `403`.
     - Add focused unit tests in `editor/test/` and `tests/test_workbench_launcher.py` proving default loopback-only rejection is unchanged, `--ui-host 0.0.0.0` without `--allow-lan-host` is refused, and explicit `--ui-host 0.0.0.0 --allow-lan-host <host>` allows that exact `Host`/`Origin` behind `reviewserver` while rejecting arbitrary hosts.
  3. **Fast cohesive single lane (`D-212`, pure CPU):** Implement, run editor tests + full offline gate, merge via `merge_guard.py`, so loop-manager can immediately host `https://embed-write-v1.review.lan.tuomovendelin.fi/` for operator `v1.0` review.
- **Overturn:** the operator only.

## D-216 — Adopt `Gemini Carbon (High)` Calm Writing Mode, `embed-write-demo`-grade Web UI Redesign, and Native Obsidian Plugin (`N1–N4`) before `v1.0` tagging (2026-12-29, operator ruling via loop-manager; under I8, I9, D-194, D-197, D-199, D-200, D-207, D-208, D-209, D-212, D-213, D-215)

- **Operator's words:** "Need to work on this, the UI or user experience are not sufficient... UI is very cluttered, very unlike the demo, the demo is clean clear and communicates directly how it works." / "It should be either obsidian or some other markdown writing app plugin, but it needs to be non-intrusive and should not react mid sentence, only for completed sentences. And for paragraphs is should give guiding recommendations what is missing, what is conflicting etc. But it shall be also similarly no clutter, still clear experience" / "As recommended, execute"
- **1-line keystone justification (`Gemini Carbon (High)` advisory pass):** Operator rejected the cluttered `editor/demo/` UI before `v1.0` tagging and pivoted to a calm, `embed-write-demo`-grade writing-mode UX + native Obsidian plugin; locking the interaction state machine and component architecture upfront prevents wasted UI churn.
- **Decided (execute N1 -> N2 -> N3 -> N4 as 4 cohesive `D-212` Neon lanes within `<= 3` `D-200` cap, `gpu.a2000:6GB` per `D-209`; hold `v1.0` git tag until operator reviews N4 live preview):**
  1. **Shared Completed-Sentence-Only Writing-Mode Invariant (Web & Obsidian):**
     - The sentence containing the caret (`COMPOSING` / `EDITING_MUTED`) **never** triggers `/v1/batch`, flashes tint, or shifts margin pills mid-sentence; untouched `SCORED` sentences keep cached overlays (`0` flicker).
     - Sentence splitter (`splitCompletedSentences`) splits on `[.?!]["')\]]*\s+` while ignoring academic abbreviations (`e.g.`, `i.e.`, `et al.`, `Fig.`, `Eq.`, `Sec.`, `Ref.`, `Tab.`, `vs.`, `cf.`, `etc.`, `Dr.`, `Prof.`, `No.`, `Vol.`, single capital initials, decimals `\d\.\d`).
     - Seals & dispatches full-sealed batch (`POST http://127.0.0.1:<port>/v1/batch` with monotonic `req_seq` + `AbortController`) only on: punctuation + space/Enter (`350 ms` debounce), cursor exit (`400 ms` dwell, `>= 3` words), paste/undo diff (`250 ms`), or Save/blur (`0 ms`).
  2. **Calm Visual Grammar (`embed-write-demo` Standard, Zero Clutter):**
     - **Single 52 px sticky top bar — delete all 7 stacked developer rows:** Port `scripts/build_showcase.py` design tokens (`--bg`, `--surface`, `--chrome`, `--ink`, `--focus`, `Inter` chrome, centered `760 px` paper starting in **top 15% of viewport, `y <= 110 px`**). Left: doc title + 7 px Save/Live dot. Right: `[Overlays | Clean]` (`Mod+Shift+O`), floating `Legend` (`D-208`), floating `Filters`, compact drawers (`Issues`, `Sources`, `Settings`, `Export`), and `Dark`. Delete `mountInsertBar`, `#doc-warning`, `#placement-limits`, `#analysis-flags-notice`, `#document-io-bar-host` empty bars, dashed boxes around headings/paragraphs, `"Unlabeled passage"` spam, `"0 synthetic samples"` bars, and raw floats (`/\b0\.\d{3,}/` -> verbal tier `High`/`Moderate` or rounded `%`).
     - **Paragraph-level guiding notes:** At most **ONE quiet margin pill per completed paragraph** (only when caret is outside `P` and `>= 1` concrete `stw.signal/v2` finding applies: priority `cross_section_consistency` -> `source_coverage` [strictly silent when no `--sources` attached] -> `section_pacing` -> `redundancy` / `contextual_density`). Clicking/hovering opens a calm, non-directive (`D-197`/`I8`) peer-context popover (`D-213`: **never** `old -> new` strikethrough diff) + `"Mark intentional"` (`RD-03`).
  3. **Milestone N1 — Shared Writing-Mode Engine & Calm Web Shell (`editor/`, pure CPU):**
     - Implement framework-free `editor/src/writing-mode.js` + full calm redesign of `editor/demo/` (`index.html`, `app.js`, styles).
     - *Acceptance:* Unit tests (`Fig. 1`, `et al.`, `e.g.`, `0.95`, paste/undo, `0` mid-sentence fetches); Chromium (`1440x900` & `390x844`, light/dark) asserting paper top `y <= 110 px`, `0` raw floats (`/\b0\.\d{3,}/`), `0` `Unlabeled passage` / `synthetic samples`, `0 px` toggle reflow.
  4. **Milestone N2 — Native Obsidian Plugin MVP (`obsidian-plugin/`, pure CPU, parallelizable once N1 core lands):**
     - Minimal TypeScript + `esbuild` bundle (`manifest.json`, `main.js`, `styles.css`, zero cloud deps) using Obsidian `requestUrl` strictly to loopback `http://127.0.0.1:<port>/v1/batch` (`I9` guard in `WorkbenchSettingTab`).
     - CodeMirror 6 `SentenceStateField` (skips YAML frontmatter, code blocks, `$$` math, tables), `BatchSyncPlugin`, non-reflowing `Decoration.mark` role tints + `<= 1` quiet paragraph margin pill, and right-sidebar `WorkbenchSideView` (`Issues` with `D-213` peer comparison, `Sources`, `Legend`).
     - *Acceptance:* Vitest CM6 typing-stream tests (`0` active-sentence decoration churn mid-sentence, strict `127.0.0.1` `I9` guard, `D-197`/`I8` lint) + headless Chromium CM6 harness (`0` raw floats, `0` `<del>` tags in peer comparisons, light/dark parity).
  5. **Milestone N3 — `Sources` Drawer, `Export` LLM Context & `Mod+Shift+P` Diff Modal (Web + Obsidian, pure CPU):**
     - Wire `Sources` drawer/tab (silent when no `--sources`), `Export` (`format_signals_for_llm_context` JSON), `"Mark intentional"` (`RD-03`), and selection-only `Mod+Shift+P` word-diff modal (`UX-01..03` + `I7` `.stw-provenance.jsonl`) with `0 px` added top-bar height.
  6. **Milestone N4 — Live `gpu.a2000:6GB` 60-WPM Typing Gate & `v1.0` Release Preview (`D-209`, `D-213`, `D-215`):**
     - Run live 60-WPM keystroke replay against `service.workbench_launcher --profile gpu --preset stage1-live --sources ...` on `gpu.a2000:6GB` (`< 5.3 GB` VRAM, warm `/v1/batch` `p95 < 100 ms`, `0` mid-sentence fetches or DOM flips, `<= 1` note pill/paragraph), add Obsidian vault install quickstart to `README.md`, and surface to loop-manager for live `embed-write-v1` `reviewserver` preview & operator `v1.0` sign-off.
- **Overturn:** the operator only.

## D-217 — Single shared UX core & versioned `stw.signal/v2` backend contract; all editor plugins must stay thin adapters (2026-12-29, operator ruling via loop-manager; under D-212, D-216)

- **Operator's words:** "We need to ensure that while we tune the user experience we can easily maintain all these plugins appropriatery without singificant increase in churn. same backend, compatible, etc."
- **Decided:**
  1. **One backend, one versioned contract:** Web (`editor/demo/`), Obsidian (`obsidian-plugin/`), and future `v1.1` VS Code LaTeX (`vscode-plugin/`) must all talk to the **exact same** loopback `service/live_analysis_server.py` (`stw.signal/v2`: `/v1/batch`, `/v1/proposals/stream`, `/v1/suppressions`). No plugin-specific backend forks or parallel schemas.
  2. **Single shared framework-free client core:** Keep all writing-mode & UX policy logic in **one shared module** (currently `editor/src/writing-mode.js` + shared palette/legend/taxonomy definitions, extractable to a single workspace package if needed): completed-sentence splitter & caret-muting state machine, debounced `/v1/batch` client + `I9` loopback guard, paragraph-level guiding-note aggregator & priority order, verbal confidence tiers (zero raw floats), `D-208` Legend definitions, and Paul Tol role colors.
  3. **Thin editor adapters only (zero copy-paste logic):** Each plugin (`editor/demo/`, `obsidian-plugin/`, future `vscode-plugin/`) owns **only** editor-specific rendering/bindings (ProseMirror / CodeMirror 6 / VS Code Decorations + thin format offset-mapper for `.tex`) and imports the shared core directly at build time — so tuning thresholds, colors, legend copy, or paragraph-guidance rules is a **single-place edit** with zero cross-plugin drift.
  4. **Parity check:** Keep a fast offline contract/build test verifying every active adapter compiles cleanly against the shared core and `stw.signal/v2`.
- **Overturn:** the operator only.

## D-218 — Fix 4 live `embed-write-v1` UX defects before `v1.0` tagging: sentence-level default overlays + visible role/mark margin pills, clean `D-208` Legend, `Inter`/`reviewserver` typography (zero dashed boxes), and concrete paragraph recommendations (2026-12-29, operator ruling via loop-manager; refines D-216, D-217)

- **Operator's words:** "`https://embed-write-v1.review.lan.tuomovendelin.fi/` seems to be labelling only the paragraphs not sentences and I do not see the marks/roles at alls or any recommendations. And the legend button reveals horrible clutter. And the default font is again the horrible one, not the reviewserver default" / "The signals seem to be visible only if I select the whole paragraph, this is not intuitive and it is hidden behind the 'issues'"
- **Observed root causes:**
  1. `editor/demo/index.html:68` still defaulted `granularity-select` to `paragraph` instead of `sentence`, painting whole-paragraph boxes with dashed grey borders and showing zero sentence-level role/mark pills.
  2. `editor/demo/app.js:596` still mounted the legacy cluttered `renderLegendPanel` table inside `#legend-panel-popover` instead of the clean 2-section `D-208` plain-English Legend (`Rhetorical Roles` + `Discourse Marks`) from `scripts/build_showcase.py`.
  3. Editor prose fell back to browser default serif (Times New Roman) with dashed borders around headings and paragraphs instead of the `reviewserver` / `embed-write-demo` `Inter` sans-serif typography.
  4. Right-margin pills only showed generic `"Cross-section note"` instead of concrete, scannable paragraph guidance (e.g., what move/source is missing, what conflicts, or what repeats).
- **Decided (1 cohesive `D-212` CPU lane updating the shared `D-217` UX core + `editor/demo/` + `obsidian-plugin/` parity):**
  1. **Always-visible sentence-level overlays & margin pills — zero selection required, never hidden behind `Issues` (`0 px` reflow):**
     - In default `Overlays` mode, **all completed sentences across the visible paper** immediately display their subtle translucent Paul Tol role highlight in place AND their left-margin **role pill + discourse-mark micro-tags** on first load and while scrolling (matching `embed-write-demo` — never requiring selecting a paragraph or opening `Issues`). Single-clicking any sentence or pill inspects it; only the single sentence actively being typed mid-sentence stays muted (`D-216`).
     - Default granularity to **`sentence`** (not `paragraph`). Highlight individual **completed sentences** in place with subtle translucent Paul Tol role tints (`color-mix(in srgb, var(--rc) 18%, transparent)`, zero dashed boxes around headings/paragraphs, zero thick left-border bars on whole paragraphs, still strictly honoring `D-216` zero mid-sentence reaction on the active sentence under the caret).
     - Render each active/focused paragraph's **sentence rhetorical role pills** (solid pill for `>= tau`, soft outline pill for moderate confidence) and **discourse mark micro-tags** (lightweight dashed tags: `hedged`, `cites source`, `quantified`, `causal`, `comparative`, `evaluative`, `signposting`, `own conclusion`) cleanly in the **left margin rail** aligned beside their sentences (`embed-write-demo` style, `0 px` text reflow).
  2. **Concrete paragraph-level guiding recommendations in the right margin:**
     - Keep at most **1 quiet pill per completed paragraph** in the right margin, but make its label **concrete and scannable** (e.g., `• Missing: Method`, `• Conflict vs Results`, `• Unaddressed source`, `• Repeated passage`, or `• 2 notes`), opening a calm popover with the specific non-directive (`D-197`/`I8`) observation, peer-context excerpt (`D-213`: zero strikethrough), and `"Mark intentional"`.
  3. **Clean `D-208` Legend popover (replace legacy `renderLegendPanel` clutter):**
     - Replace the cluttered legacy table inside `#legend-panel-popover` with the exact clean 2-section `D-208` Legend from `scripts/build_showcase.py` / shared UX core: **Rhetorical Roles** (color pill + 1-line plain-English definition + solid vs outline confidence key) and **Discourse Marks** (dashed micro-tag + 1-line plain-English definition). Zero internal IDs, zero legacy tables, zero clutter.
  4. **`reviewserver` / `embed-write-demo` typography & clean paper sheet:**
     - Apply `'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif` across both chrome AND editor prose (matching `reviewserver` / `embed-write-demo`), and **remove all dashed borders** (`border: ... dashed`) from headings and paragraphs inside `.ProseMirror`.
  5. **Hardened `D-213` Chromium verification (both default view AND open `Legend`):**
     - Assert in headless Chromium (`1440×900` light/dark): default granularity is `sentence`, computed `fontFamily` on `.ProseMirror p` includes `Inter` / sans-serif (never serif/Times), `0` dashed borders on `.ProseMirror p`/`h1`/`h2`, visible sentence-level role tint spans & left-margin role/mark pills, concrete right-margin paragraph guidance text, and clean open `Legend` screenshot (`output/d218-checks/{default,legend-open}.png`) for loop-manager inspection before relaunching `embed-write-v1`.
- **Overturn:** the operator only.

## D-219 — Final `v1.0` default-granularity fix (`server.js:82`) + `v1.1` VS Code LaTeX Workshop plugin (`vscode-plugin/`) as thin `D-217` adapter (2026-12-30, operator ruling via loop-manager; under I8, I9, D-212, D-216, D-217, D-218)

- **Operator's words:** "As recommended 1" (approving: fix `editor/demo/server.js:82` `'sentence'` default + `PR #2053` minor cleanups so `v1.0` is ready to tag, then build `v1.1` VS Code LaTeX Workshop plugin on the `D-217` shared UX core).
- **Decided (execute as two cohesive `D-212` pure-CPU lanes within `<= 3` `D-200` cap):**
  1. **Lane 1 (`v1.0` final polish — immediate P0):**
     - Change `overlay_defaults.granularity` in `editor/demo/server.js:82` from `'paragraph'` to `'sentence'` so fresh `GET /api/settings` matches `D-218` out of the box (update affected unit tests accordingly).
     - Close the 3 non-blocking `PR #2053` minor residuals: `stripSentenceSuffix` in `redundancyPairKeyOf` (`editor/demo/live-analysis.js:1730-1750`), `buildProposalSignalsContext` / `editLogContextFor` (`editor/demo/app.js`), and `stripSentenceSuffix` export in `editor/src/ux-core.d.ts`.
     - Verify editor tests + full offline gate, merge via `merge_guard.py`, and confirm `v1.0` is clean to tag.
  2. **Lane 2 (`v1.1` VS Code LaTeX Workshop plugin — `vscode-plugin/`, thin `D-217` adapter):**
     - Build a minimal, 100% offline (`I9`) TypeScript + `esbuild` VS Code extension (`vscode-plugin/`) supporting **`.tex` (LaTeX Workshop)** and **`.md`** files by importing our **`D-217` shared UX core** directly and talking strictly to loopback `http://127.0.0.1:<port>/v1/batch` (`stw.signal/v2`, strict `127.0.0.1` guard).
     - **LaTeX-aware prose extractor & exact offset mapper (`vscode-plugin/src/latex-mapper.ts`):** Skips preambles (before `\begin{document}`), `%` comments, and non-prose environments (`equation`, `align`, `gather`, `table`, `figure`, `tikzpicture`, `lstlisting`, `verbatim`, `minted`); unwraps inline formatting (`\textbf`, `\emph`, `\textit`, `\texttt`) while preserving citation cues (`\cite`/`\citep`/`\citet`) so `cites_source` works accurately, mapping clean sentence spans back to exact `.tex` source ranges (`0 px` reflow).
     - **Calm writing-mode parity (`D-216`/`D-218`):** `TextEditorDecorationType` translucent Paul Tol tints on completed sentences only (`0` mid-sentence flicker under cursor), quiet gutter/hover markers (`<= 1` concrete paragraph recommendation per completed paragraph), calm sidebar Webview (`Issues` with `D-213` peer comparison, `Sources`, `D-208` `Legend`, `Export` LLM context JSON), `"Mark intentional"` (`RD-03`), and opt-in `Mod+Shift+P` selection-only diff proposal command.
     - **Verification:** Offline unit tests for `latex-mapper` (equations, comments, `\cite`, nested braces, `Fig.~\ref{...}`, `e.g.`, `et al.`, exact source-offset round-trip), typing-stream zero-mid-sentence-churn tests, strict `127.0.0.1` `I9` guard tests, `D-217` shared-core build/parity check, and VS Code install section in `README.md`.
- **Overturn:** the operator only.
