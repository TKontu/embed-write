# TODO — Master Tracker

**Project:** Semantic Text Workbench
**Design:** `architecture.md` (revision 2, 2026-11-22)
**Status:** pre-implementation, Phase 0 not started

---

## Goal

1. **Stage 1:** help experts write reports in their genre's patterns.
2. **Stage 2:** write those reports automatically, with the expert reviewing.

The system learns a genre's patterns from a corpus of good reports, shows the expert how a draft fits them, steers LLM output toward them, and logs every expert correction as training data.

---

## Two tracks

| Track | Content | Who | Limited by |
|---|---|---|---|
| **E — engineering** | Document model, editor, embedding service, pattern-model code, overlays, harness | Agents | Mechanical acceptance checks |
| **R — research** | Corpus selection, move inventory, annotation, blind judgments, gate verdicts | The expert | Expert attention |

Task markers in every todo file: `[A]` agent-executable with a mechanical check · `[H]` needs the expert's judgment · `[A→H]` agent prepares, human decides.

Track E can start today. Track R decides whether the project continues.

---

## Subsystem documents

| Doc | Subsystem | Tasks | `[A]` | `[H]` | `[A→H]` | Done |
|---|---|---|---|---|---|---|
| `todo-01-experiments.md` | Gates G-01 to G-11 | 58 | 30 | 16 | 12 | 0 |
| `todo-02-embedding.md` | Embedding service, cache | 28 | 28 | 0 | 0 | 20 |
| `todo-03-document-model.md` | Markdown round-trip, node identity | 24 | 24 | 0 | 0 | 20 |
| `todo-04-analysis.md` | Pattern model, two-layer analysis | 47 | 45 | 0 | 2 | 18 |
| `todo-05-visualization.md` | Overlays, legend, inspector | 35 | 30 | 5 | 0 | 0 |
| `todo-06-editor.md` | Editor, app shell | 39 | 38 | 1 | 0 | 9 |
| `todo-07-proposals.md` | Proposals, verification, edit log, automatic drafting | 46 | 43 | 3 | 0 | 8 |
| `todo-08-evaluation.md` | Evaluation harness | 29 | 26 | 2 | 1 | 1 |
| `todo-09-corpus.md` | Reference corpus, annotation, source items | 35 | 22 | 11 | 2 | 4 |
| **Total** | | **336** | **281** | **38** | **17** | **60** |

The 38 `[H]` tasks are the critical path.

---

## Phase progress

| Phase | Track R | Track E | Exit criterion | Status |
|---|---|---|---|---|
| **0** | Corpus, move inventory, annotation, **G-01**, **G-02** | Harness, ingestion, annotation tool, document model, embedding service, editor start | Both fatal gates pass, or stop | ☐ |
| **1** | G-03, G-05, G-06 | Classifier, sequence model, exemplar index, register profile | Pattern model reproduces expert labels on held-out reports | ☐ |
| **2** | G-09 | Editor complete, overlays, legend, inspector | Expert reads a report's structure from the overlay | ☐ |
| **3** | G-04 | Two-layer live analysis, distillation | Live overlay stable and trusted | ☐ |
| **4** | G-07, G-08 | Proposals, verification panel, edit log | **Stage 1 in daily use** | ☐ |
| **5** | Blind review of drafts | Source grounding, automatic drafting, review flow | Drafts accepted with bounded corrections | ☐ |
| **6** | G-10 | Fine-tuning from the edit log | Fine-tuned model adopted or dropped | ☐ |
| **7** | — | Hardening, packaging | — | ☐ |

---

## Gate status

Thresholds are proposals until confirmed; see `todo-01-experiments.md`.

| Gate | Question | Blocks | Status |
|---|---|---|---|
| **G-01** | Can the genre's moves be recovered reliably? | **everything in Track R, the pattern model** | ☐ |
| **G-02** | Do exemplars + critic steer LLM output to the genre? | **proposals, automatic drafting** | ☐ |
| G-03 | Embedding model and chunking strategy | model default | ☐ |
| G-04 | Is the fast layer close enough to the slow layer? | live provisional results | ☐ |
| G-05 | Sequence fit | missing and misplaced move flags | ☐ |
| G-06 | Register fit | off-register flags | ☐ |
| G-07 | Support mapping | unsupported-claim flags | ☐ |
| G-08 | Meaning-preservation check | proposal filtering | ☐ |
| G-09 | Overlay legibility | text tinting | ☐ |
| G-10 | Fine-tuning vs exemplars + critic | fine-tuned model | ☐ |
| G-11 | Topic overlay (optional) | topic overlay | ☐ |

---

## Critical path

**Planning order (D-009, operator 2026-11-25, record in PR #246):** until G-01 and G-02 have actual result files, lanes come only from, in this order:

1. **G-01/G-02 enablers:** corpus ingestion (CO-04, CO-06, CO-08, CO-10), move-inventory draft (MV-02), annotation tool and sampling (AN-01, AN-02), LLM pre-labels for the expert to confirm or overturn (G-01.4), the κ harness (G-01.5), the G-02 notes/generation/blind-pair runner (G-02.2, G-02.3, X-04), preregistration drafts with proposed thresholds for the expert (G-01.1, G-02.1 are `[H]`; agents prepare only).
2. **Thin demo:** a Tauri shell (AP-01) with the Milkdown editor (ED-01) that opens one real report, round-trips it, and shows provisional move overlays with a legend.
3. **Anything that cuts the expert's effort per judgment.**

Later-phase rows (proposals, generation, fine-tuning, distillation, extra signals) wait unless they are a direct dependency of 1-3. The tracks below remain the long-run shape.

**Re-rank after D-018 (R276, 2026-11-29, supervised round 8):**

- **Ruling:** the operator closed `genre-target` (D-018, PR #700, merge 55a876f): a genre is a kind of writing (what a report does), not a subject area; an area is metadata. The expert names and confirms the genres; agents propose candidates with counts only.
- **What it changes:** steps (c) and (d) of the R275 order below are replaced. The decision page (d) is no longer owed. The G-02 real-corpus rehearsal (c) waits: G-02 runs per genre and needs a genre's exemplar pool, which does not exist before the split.
- **Biggest reducible risk now:** whether the 65 documents hold any kind of writing with enough documents for a reference corpus (the 20-report need), and whether the kinds can be told apart mechanically at all. Evidence so far: discovery clusters cut across areas (NMI against area 0.082 to 0.089) and position carries a weak but above-chance signal (R275/A1); shared headings cover 11 % of heading occurrences (R274/A2).
- **Order within D-009 item 1 from here:** (a) candidate genres by kind of writing: group documents by their structure (section-type candidates they contain, discovery-cluster profile, length), report counts only (documents per candidate against the 20-report need, stability of the grouping, spread across areas without names) and write a private list per candidate for the expert to name, merge, split or reject (todo-09 CO-15, R276/A1); (b) the run sheet gains the pre-label command for an intake that skipped it (R275/A2 residual, todo-01 G-01.6, R276/A2); (c) once the expert has confirmed a split: intake, sample and discovery per confirmed genre, then the G-02 rehearsal on one genre. Thin-demo polish, heading tooling and tool hardening still wait.
- **Still owed and unchanged:** a local LLM (`local-llm`), MV-01, the G-01.1/G-02.1 thresholds, the sample cap, the 3 stub sources. `genre-target-areas` (which areas count) reads as overtaken by D-018 but is the operator's to close.

**Strategic re-rank (R275, 2026-11-29, D-014 strategic round, supervised round 6):** *(dated record: `genre-target` is closed by D-018 and steps (c) and (d) are replaced, see the block above.)*

- **Observed on main (bf3f0f0):** no gate has run; `experiments/results/` holds no G-file; Phase 0 is open; `input/` is unchanged since 2026-11-28 (65 PDFs in 7 areas). Since the R257 re-rank the real corpus has been through: a full MinerU intake (R261), a 300-item sample from 32 documents, two discovery runs (NMI against area 0.082 and 0.089), two real reports in the demo, and a heading inventory with section-type candidates (R272 to R274). Still owed and unchanged: the genre ruling (`genre-target`, `genre-target-areas`, open since 2026-11-27/28), a local LLM (`local-llm`; planner probe today: no model server, no listening endpoint in this container), MV-01, the G-01.1/G-02.1 thresholds, the sample cap, the 3 stub sources.
- **Drift corrected:** R262 to R271 (10 rounds) removed escape characters from a no-edit save and hardened loop tools; R272 to R274 built heading tools. The first was thin-demo polish and is finished for planning purposes (4 lines left, a design choice). The second answered its question (todo-03 HI-04, R274/A2): shared headings cover 11 % of heading occurrences, so more heading tooling does not bring feedback earlier. Neither line is continued without a new real-run finding or the expert using the tools.
- **Priority check:** D-009 item 1 still gives the earliest real feedback; the order within it changes. What the loop can still add without the operator is (a) evidence for the genre ruling and (b) proof that the expert's first G-01 session will run on the real data.
- **Biggest reducible risk:** architecture section 10's fatal risk, seen on this corpus: seven subject areas may not be one regular genre, and the operator's ruling has waited two days with only one kind of evidence (clusters do not follow area). The loop cannot settle it (G-01 is the expert's), but it can measure, by automatic counts, whether a sentence's place in its document says anything about its cluster, overall and inside each area (R275/A1, MV-02). Behind it: the G-01 chain has run end to end only on synthetic data; R275/A2 rehearses it on the real sample with scripted stand-in labels (G-01.6).
- **Order within D-009 item 1 from here:** (a) R275/A1 positional regularity record; (b) R275/A2 real-corpus G-01 chain rehearsal and the fixes it exposes; (c) the same rehearsal for G-02 on the real corpus (g02_notes, g02_pool, stub generation, session) if (b) finds the pattern worthwhile; (d) one decision page for the operator that puts the genre evidence (area spread, heading coverage, positional regularity, documents per area against the 20-report need) beside the options, replacing the scattered open notes. Thin-demo polish, heading tooling and tool hardening wait.
- **Only the operator or expert can move the critical path:** unchanged. If `genre-target` and `local-llm` stay open after (a) to (d), the loop has no further D-009 work that a real run exposed, and rounds should end `wait` on the operator, not invent polish.

**Strategic re-rank (R257, 2026-11-28, D-014 strategic round):**

- **Observed on main (d255b2e):** no gate has run; `experiments/results/` holds no G-file; Phase 0 is open. What changed since R231: a real corpus arrived (65 PDFs in 7 subject areas under `input/publications/`, private), PDF intake goes through MinerU (D-016) and runs straight over the folder with exit 0 (R255, `docs/intake/readers-canon-r255.md`). R252 to R256/A3 worked on conversion fidelity (CO-04, CO-05), on the operator's quality check, and R257/A1 (MinerU retry timeout, merged 74bcece) continues it. Nothing downstream of conversion had touched the real corpus: no discovery run, no look at the annotation sample, no real report in the demo. Still owed by the operator or expert and unchanged: the genre (`genre-target`, `genre-target-areas`), a local LLM (`local-llm`), MV-01, the G-01.1/G-02.1 thresholds, the 3 stub sources.
- **Priority check:** D-009 item 1 still gives the earliest real feedback, and D-011 (demo on synthetic data) no longer leads, because real data exists (D-011: enablers first whenever real data exists). Within item 1 the order changes: conversion polish no longer comes first by default. A conversion fix is planned when it changes what the expert will see in a sample, a cluster report or the demo.
- **Biggest reducible risk:** the expert's first hour on the real corpus would be wasted. Planner probe of the R255 sample (planner run on main d255b2e, automatic, counts only, placeholder genre `examples/demo/genre.json`): `annotate.resolve_items` resolves 300 of 300 entries, but 192 of 300 come from one area and 268 from two of seven (26 documents; seats follow sentence count, so a few very long documents take the sample); 20 of 300 items have no letter and 37 are under 15 characters (median 60 characters; the planner infers, without reading the text, that these are PDF line fragments, the CO-04 (c) reflow defect seen from the G-01 side); every item is section type `unknown`, since no genre file with section types exists. Behind it stands the fatal risk of architecture section 10: seven subject areas may not be one regular genre, and the loop has no evidence either way.
- **Order within D-009 item 1 from here:** (a) a sample fit to annotate: per-document cap and no non-sentence items (R257/A2, AN-02); (b) the first real-corpus move discovery with a counts-only summary of whether clusters follow subject area or cut across areas (R257/A3, MV-02), as evidence for the operator's genre ruling and material for the expert's MV-01/MV-03; (c) CO-04 (c) paragraph reflow, because it repairs the sentence unit itself, then (b) OCR-forced retry; (d) one fresh intake run that shows (a) to (c) and the R256 fixes together and replaces the R255 output; (e) one real report in the demo (D-011 "the only remaining step"). Thin-demo polish (item 2) and tool hardening wait behind these.
- **Only the operator or expert can move the critical path:** the genre ruling decides section types, the sample strata and what G-01 measures; without a local LLM there are no pre-labels, no cluster names and no G-02. More loop rounds add readiness and evidence, not gate results.

**R259 outcome (2026-11-28):** steps (c) and (d) ran, (d) only in part. (b) OCR-forced retry was measured and not built (R259/A1, PR #645: it helps neither document). (d) the fresh intake (R259/A2, PR #647, merge 42659b2, `docs/intake/readers-canon-r259.md`) shows the R256 to R258 fixes on the 49 PDFs that reached MinerU, but 16 of 65 fell back to pypdf: MinerU was unreachable for seconds at a time early in the run and the connection-error retry does not wait. Counts are automatic (executor, reviewer recounted), not expert judgment; detail in todo-09 CO-04. Next: (d') make the retry wait for the service, then re-run the intake; (e) one real report in the demo can start now from a MinerU-converted document of this run.

**R261 outcome (2026-11-29):** (d) done: the full intake ran through MinerU with no fallback (R261/A1, PR #653, merge 354690f, `docs/intake/readers-canon-r261.md`): 65 of 65 PDFs on mineru, 0 failed, 22 of 73 files flagged (R259: 31), round trip 65 of 65, annotation sample 300 from 32 documents. The R260 health wait was not exercised (no outage). The docmodel fix for the no-edit save (R261/A2, PR #652) is **not merged**: four independent reviews each found bare links that reparse differently; the lane is repairing it with a reparse check (todo-03 DM-02). R261 stays open for A2. Counts are automatic (executor, reviewer recounted), not expert judgment. Next: review and merge the repaired #652 and re-count the no-edit save on the R260 copies; then, on the R261 output, a fresh real-corpus move discovery (MV-02 counts-only summary) and a count of converted URLs holding a backslash (CO-04).

**R272 (2026-11-29, closed in supervised round 3 after the restart):** two Claude lanes (D-008; Codex usage-limited, OpenCode key rejected), both merged after a default-model review-lens review each. A1 (PR #689, merge b2164b1): heading inventory CLI for HI-04; real run on the R261 intake output, counts in `docs/intake/heading-inventory-r272.md` (automatic, not expert judgment); gives the expert a starting list for section types. A2 (PR #690, merge e34dfd3): optional dark-theme legend palette validated and emitted (LG-05), unused until real colours exist (LG-01 [H]). Both rows stay partial; details in todo-03 and todo-05. The diagnosing round found no fault: the lanes needed about ten minutes and the round before checked them after one.

**R274 closed (2026-11-29, supervised round 6, strategic):** both Claude lanes (D-008) merged after a default-model review-lens review each and a planner gate rerun at each head. A2 (PR #695, merge bf3f0f0): the heading inventory's summary says how much of the corpus shared headings cover (todo-03 HI-04): 48 of 65 documents hold a shared heading, but shared headings are 438 of 4030 heading occurrences. A1 (PR #696, merge 4535be5): `section-types --variants` groups likely heading variants under each candidate (todo-09 CO-13); the planner's own real run at the lane's first head exited 2 (below-threshold alias collisions), a fixer repaired it and the new head was reviewed again. seen: planner runs on main 4535be5, gate 2185 OK (skipped=4), `section-types --variants` exit 0 with 67 candidates and 319 variants (automatic counts, not expert judgment). Both rows stay partial until the expert's genre file exists. R275 opened against the strategic re-rank above: A1 positional regularity of discovery clusters (MV-02), A2 real-corpus G-01 chain rehearsal (G-01.6).

**R275 closed (2026-11-29, supervised round 8, diagnosing round D-012):** both Claude lanes (D-008) merged after a default-model review-lens review each and a planner gate rerun at each head (OK, skipped=21). The diagnosing round's cause was `other`: no lane had failed; both were still running when round 7 ended `wait` and had finished by takeoff. A1 (PR #698, merge c068d90, reviewed head 2a8b853): `move_discovery` records each sampled sentence's place in its document and `spread` reports NMI of cluster against position decile with a seeded permutation baseline, overall and per group (todo-09 MV-02). Real run on the R261 intake output (`docs/discovery/readers-canon-r275.md`): NMI(cluster, position) 0.0289 against a permutation mean of 0.0056 and p95 of 0.0070; above chance in 7 of 7 groups; 5 of 8 clusters less flat than chance. Position carries a weak signal about cluster; this says nothing about whether the expert's moves are recoverable (G-01) and is not a genre verdict. A2 (PR #699, merge 89918a7, reviewed head cd10871): the G-01 chain ran end to end on the real 300-item sample with scripted stand-in labels and a loopback stub, every step exit 0, no code change needed (`docs/intake/g01-chain-rehearsal-r275.md`; todo-01 G-01.6); one new regression test for the route where intake skipped pre-labels. Counts are automatic (executor; reviewers recounted from the private outputs), not expert judgment, not gate evidence. seen: planner rerun on main 55a876f: `report` exit 0 in 725 s, `spread` exit 0, spread output identical to the lane's; gate on main 89918a7 OK (skipped=4). The operator's genre ruling arrived during the round (D-018, PR #700, merge 55a876f); see the re-rank after D-018 above. R276 is planned against it.

**R273 closed and diagnosing round (D-012, 2026-11-29, supervised round 5):** cause other (waiting on running lanes; same as rounds 13, 15, 17 and 20 of the earlier run): round 4 checked the two Claude lanes at 16:07 UTC, about four minutes after their start, and ended `wait --cause lane-running`; they opened PRs #692 and #693 at 16:09 and 16:10, and the supervisor counted the wait as no advance. No tool is broken, no lane died and nothing new is owed. Both merged after a default-model review-lens review each (ready, no must-fix) and a planner gate rerun at each head. A1 (PR #693, merge 5b5c81f): `genre_scaffold section-types` drafts placeholder section-type candidates from the heading inventory for the expert to merge, rename and delete (D-009 item 3; todo-09 CO-13). A2 (PR #692, merge de4e636): the heading inventory no longer counts the false headings the R272 review found (todo-03 HI-04). seen: planner run of both tools on main 5b5c81f over the R261 intake output, exit 0: inventory counts unchanged from R272 (65 documents, 4030 headings, 3477 distinct, 67 in >= 2 documents), 67 candidates drafted (automatic, not expert judgment); gate OK (skipped=4) on main. Planner probe (automatic, counts only, no heading read): stripping section numbering would merge only 19 groups of the 3477 distinct headings (158 carry a number prefix), so numbering is not why 3410 headings occur in one document only; no lane planned for it. Both rows stay partial until the expert's genre file exists. Residual unchanged (operator's `no-advance-breaker`): a wait on a running lane still counts toward no-advance.

**R271/A1 (2026-11-29, supervised round 27):** merged (PR #685, merge 421e2b8, reviewed head 2fa1d9f, default-model review APPROVE; Claude lane, Codex usage-limited): tests only. A non-pairing `~` beside strong, emphasis, code and link boundaries stays bare on a no-edit save, and pairable ones keep the escape. The linear-cost test now uses a warm-up and the best of 3 runs, bound 3x baseline + 20 ms, and adds a doubling check. seen: docmodel 360/360, gate 2120 OK (skipped=4) at the head (executor; planner re-ran both). No serialize.js defect found. Closes the PR #683 residuals. Residual: the timing bounds depend on the machine; at a small baseline the +20 ms slack dominates the ratio check. **R271/A2 (supervised round 27):** merged (PR #686, merge fc0f95f, reviewed head 2020db5, Fable review D-014 APPROVE; Claude lane): tests only, five `_last_failed` cases (100000-deep JSON RecursionError, invalid UTF-8, missing file, non-list JSON, valid list). seen: reviewer killed 8 of 8 mutations of `_last_failed`; gate 2125 OK (skipped=21, run from the lane worktree without docmodel node_modules; planner and reviewer). Closes the R270/A1 RecursionError residual. R271 closed. Residual: the result file is still unlinked before the worktree remove (R269 entry).

**R270/A1 (2026-11-29, supervised round 23):** merged (PR #681, merge 12c6faf, reviewed head d7dc636, Fable review D-014 APPROVE): `lane_cleanup` treats a deeply nested JSON result, round ledger or failed-state file (RecursionError) as unreadable and holds or skips it instead of crashing (fails closed); gate 2120 OK (skipped=21) on the head. seen: round 23 sweep ran on main after merge (closed tab, removed r270-a1). Residuals: `_last_failed` RecursionError handler untested; result file unlinked before worktree remove. R270 closed in supervised round 24.

**R270/A2 (2026-11-29, supervised round 24):** merged (PR #683, merge 5180b44, reviewed head 6d001ec, default-model review APPROVE; Claude lane, Codex usage-limited): a no-edit save leaves a `~` bare in a multi-tilde block when no same-length run can pair with it (GFM flanking), still only in the reparse-verified relaxed form. seen: executor recount, file 2 escaped `~` lines 2 -> 0, changed lines 5 -> 4 (automatic, not expert judgment); docmodel 351/351, gate 2118 OK (skipped=4) on the head; reviewer fuzz 60k strings reparse-equal. Residuals: no test for `~` next to a mark boundary (fallback covers it); loose timing bound in the linear-cost test.

**R269 closed (2026-11-29, supervised round 20):** all three lanes merged in this round; final main 273023f: gate 2118 OK (skipped=4), docmodel 343/343, editor 361/361, browser smoke 29 passed (run on a0af7a9). A1 merged (PR #677, merge b1836eb, reviewed head 4c76aa0, Fable review D-014 ready): `lane_cleanup` no longer holds a lane as dirty when its only untracked entry is a top-level `.agent-runs-result.json` recorded in `.agent-runs/R<N>/results/` with equal `head_sha` and `packet_sha256`; under `--go` the file is removed right before `git worktree remove` (never `--force`). seen: the sweep on this host then removed r265-a1, r266-a1, r266-a2, r267-a1, r268-a1, r269-a1 and r269-a2 and closed 7 tabs (round 20 sweep output). Residuals from the review, none blocking: `_json_object` does not catch `RecursionError`, so a deeply nested result file would crash the sweep and preflight (fails closed); the result file is unlinked before the remove, so a failed remove leaves the lane without it (the record exists); `lane_cleanup` run from a lane worktree sees no lanes. A3 merged (PR #679, merge 273023f, reviewed head 478df21, independent review ready): a no-edit save of the two real report copies changes 0 and 5 lines, was 1 and 117 (todo-06 DE-05, todo-03 DM-02, `docs/demo/no-edit-save-r269.md`; counts automatic, reviewer recounted the totals). A2: next entry. Next under D-009 without the operator's genre ruling: little is left that a real run exposed (the 5 remaining lines need a design choice or source-escape tracking); the critical path waits on `genre-target` and `local-llm`.

**R269/A2 merged and diagnosing round (D-012, 2026-11-29, supervised round 20):** cause other (waiting on running lanes; same as rounds 13, 15 and 17): rounds 18 and 19 found the Claude lane R269/A1 still running, round 19 added R269/A2, and the supervisor counted the rounds as no advance. No tool is broken, no lane died and nothing new is owed; Codex re-probed at 13:5x UTC is still usage-limited until 2026-11-30 08:24 UTC. A2 merged (PR #676, merge a0af7a9, reviewed head d30d80c, independent review ready): D-009 item 2, the browser smoke shows Ctrl+2 and Ctrl+4 to 6 with the toggle back in a real headless Chromium. seen: planner run on main a0af7a9, 29 passed, 0 failed; gate 2110 OK (skipped=4); editor 361/361; synthetic, LLM-built sample. Detail in todo-06 ED-04. R269 stays open: A1 (`lane_cleanup` treats a recorded `.agent-runs-result.json` as not dirty; high-risk, Fable review D-014) is still running, and A3 (item no-edit-save-escapes, todo-06 DE-05: the escape backslashes a no-edit save still adds on two real reports, 1 and 117 lines by the R262 count) was planned and started this round, because the browser-smoke residuals left are polish and this one came from a real run (R231 rule). Tooling notes: a lane's result file must use the ledger shape (`assignment` "A2", `status` "result-ready", `checks` as a list) or `round.py record` refuses it (the planner normalised A2's; the A3 task text now states the shape); `lane_cleanup` reads any HANDOFF.md line containing "carried" as carrying every lane named on it, so the held-items line must not use that word. Residual unchanged (operator's `no-advance-breaker`): a wait on a running lane still counts toward no-advance.

**R267 closed and diagnosing round (D-012, 2026-11-29, supervised round 15):** cause other (waiting on a running lane, executor-limit behind it; same as round 13): round 14 found the Claude lane R267/A1 still running at 12:20 UTC and ended `wait --cause lane-running`; the lane finished with PR #672 at 12:30, and the supervisor counted the wait as no advance. Nothing failed and no tool is broken. A1 merged (PR #672, merge b5a5e62, reviewed head 0e691a5, independent review ready): D-009 item 2, `npm run smoke:browser` shows the thin demo's keyboard paths in a real headless Chromium. seen: planner run on main b5a5e62, 8 passed, 0 failed; gate 2110 OK (skipped=4), editor 361/361; synthetic, LLM-built sample. Detail and residuals in todo-06 ED-04. Residual unchanged (operator's `no-advance-breaker`): a wait on a running lane still counts toward no-advance until the supervisor process is restarted with the R266/A1 prompt and the breaker code is changed.

**R268 closed and diagnosing round (D-012, 2026-11-29, supervised round 17):** cause other (waiting on a running lane; same as rounds 13 and 15): round 16 found the Claude lane R268/A1 still running at 12:43 UTC and ended `wait --cause lane-running`; the lane finished with PR #674 at 12:57, and the supervisor counted the wait as no advance. No tool is broken and nothing is owed that was not already. A1 merged (PR #674, merge c7da1ac, reviewed head 50d8969; independent review needs-fix at 2a88311 for a leaked Chromium temp profile, planner fix, ready at 50d8969): D-009 item 2, the browser smoke now shows Ctrl+E, Ctrl+1/3, the FM-03/FM-04 input rules, FM-06 Backspace and FM-05 paste in a real headless Chromium. seen: planner run on main c7da1ac, 25 passed, 0 failed; gate 2110 OK (skipped=4); editor 361/361; synthetic, LLM-built sample. Detail and residuals in todo-06 ED-04. Note for planners: the configured gate needs the checkout's `.venv` (`.venv/bin/python -m unittest discover -s tests`); the system `python3` lacks `pysbd` and reports 40 import errors that are not regressions. Residual unchanged (operator's `no-advance-breaker`): a wait on a running lane still counts toward no-advance.

**R266 closed and diagnosing round (D-012, 2026-11-29, supervised round 13):** cause other (waiting on running lanes, executor-limit behind it): round 12 found both R266 Claude lanes still running and correctly ended `wait --cause lane-running`; nothing failed, and both lanes had finished with PRs when round 13 started. A1 merged (PR #669, merge b81be1b, reviewed head bcdbfc0, Fable review D-014 ready): the round prompt tells a round whose only work is carried, still-running lanes to refresh HANDOFF.md and end `wait --cause lane-running`, not `continue`; takes effect when the supervisor process is next restarted (the running one holds the old prompt). A2 merged (PR #670, merge 9153e23, reviewed head 6c52934, independent review ready): heading edge spaces and tabs survive a save (DM-02 residual, todo-03). seen: gate OK (skipped=4) and docmodel 326/326 on main 9153e23; synthetic only. Residuals: (supervisor, breaker code, operator's `no-advance-breaker`) wait rounds still count toward no-advance, and a lane finishing just before a wait starts can idle up to 1 h; the supervisor.md sentence cites D-017 for a rule that comes from the R265 diagnosis; DM-02 residuals in todo-03.

**R265 closed and diagnosing round (D-012, 2026-11-29, supervised round 11):** A1 merged (PR #667, merge 06a3819): image with `|` in a table-cell destination/title is a fixed point (DM-02 residual, tests only; passes at base). The supervisor saw main unchanged across 3 rounds (8 to 10). Cause (other: round cadence, executor-limit behind it): nothing failed. The Claude lane R265/A1 (Codex usage-limited until 2026-11-30 08:24 UTC) ran about 7 minutes, 11:37 to 11:44 UTC. Rounds 9 and 10 found only that running lane, could not plan (an open round blocks `round.py init`) and each ended `continue` after about 2 minutes, so three rounds passed in under 10 minutes and the breaker tripped although the lane finished on time. The same pattern caused the R237 diagnosing round. Fix planned as R266/A1: the round prompt tells a round whose only possible work is carrying running lanes to end with `--outcome wait --cause lane-running` (D-017: at most 1 h, ends when the lane reports, never escalates) instead of `continue`.

**R264/A1 (2026-11-29, supervised round 5):** autolink before `\|` in a table cell is now a fixed point (PR #663, merge c82cb27). R264 stays open for A2 (CO-04, Claude lane running). Codex config still broken (operator-owed).

**R264 closed (2026-11-29, supervised round 7):** A2 merged (PR #665, merge 2ca7391): trailing `_`/`*` in autolink URLs stays bare (CO-04 residual, tests only). Codex config fixed; Codex usage-limited until 2026-11-30 08:24.

**R263 close (2026-11-29, supervised round 2):** A1 table-cell edge-space fixed point merged (PR #661, merge e739162); the R261 table-cell non-idempotent residual is closed. Residuals: autolink before `\|` in a cell; headings unchecked. Codex still fails to load its config (operator-owed).

**R262 close (2026-11-29):** A1 linear closing-`#` escape and no-edit save recount merged (PR #658, merge 670cc99); A2 MinerU URL `_` backslashes fixed at ingest (PR #659, merge 25777d0; 15 -> 0 on 3 PDFs). Residuals: `\>` in link targets (design choice), table-cell non-idempotent case.

**R261 close (2026-11-29, supervised round 1):** A2 bare-autolink save fix merged (PR #652, merge f31bd62; residual quadratic parse on `# URL###...`), A4 link-backslash counts merged (PR #655: 242 of 567 bare URLs hold a backslash, inferred converter-origin), A3 first full-corpus move discovery merged (PR #656: NMI 0.089 against subject area, clusters mostly do not follow area). Next: recount the R260 no-edit save, the heading-URL parse cap, then operator-owed items.

**R260 outcome (2026-11-29):** (d') done in code: the connection-error retry now waits for MinerU /health (R260/A1, PR #650, merge d285435), not yet seen live. (e) ran: two real reports render in the demo and a typed edit changes one line, but a save with no edit rewrites links and escapes (R260/A2, PR #649; todo-06 DE-05). Counts are automatic (executor, reviewer recounted), not expert judgment. Next: re-run the intake on main through MinerU (one lane on MinerU at a time); a docmodel fix so a no-edit save keeps bare URLs and avoids extra escapes.

**Strategic re-rank (R231, 2026-11-27, D-014 strategic round):**

- **Observed on main (566c84a):** no gate has run; `experiments/results/` holds no G-file; Phase 0 is open. `input/` is unchanged since 2026-11-26 (one folder, 2 documents, 179 sentences by the R201 count). The operator notes `input-causeries` and `local-llm` and the expert's three actions (boilerplate flags, the 7 inferred boundaries, the genre file) are all still open.
- **Drift corrected:** R217 to R230 (14 rounds) hardened single tools against rare inputs (NUL bytes, symlink loops, directory fsync). None of it brings feedback earlier. From now on a residual is planned only if a real run or a chain rehearsal exposed it, or it can lose or corrupt the expert's work.
- **Biggest reducible risk:** the two fatal-gate paths had never run as chains, so the expert's first session would have been the integration test. R231 confirmed it: G-02 had no way to put generated text in front of the expert or to turn choices into a result, and the G-01 steps intake printed ended with no usable labels and a crash. Both chains now run end to end on synthetic data (todo-01 G-01.6, G-02.4, G-02.5).
- **Order within D-009 item 1 from here:** (a) a G-02 chain rehearsal in the style of tests/test_g01_chain.py (g02_notes -> g02_generate -> g02_session -> blind_ui -> g02_draft on a stub model), fixing what it finds; (b) one expert-facing run sheet listing every owed step for G-01 and G-02 in order with the exact command, built from the tools' own next_steps; (c) residuals those rehearsals expose (first: g02_session `--expected-sections`, intake `--repeat-fraction`, the g02 hint reading the confirmed threshold). Item 2 (thin demo) and item 3 follow when (a) to (c) have no ready row.
- **Only the operator or expert can move the critical path:** corpus ruling and size (`input-causeries`, `corpus-size`), a local LLM (`local-llm`), MV-01 seed list, G-01.1/G-02.1 thresholds. If these stay open, more loop rounds add readiness, not feedback.

**R232 outcome (2026-11-27):** items (a) and (b) above are done. (a) tests/test_g02_chain.py runs g02_notes -> g02_generate (stub) -> g02_session -> blind_ui (HTTP) -> g02_draft on each stage's printed line (PR #575, merge 812ab89); it added the missing next-step lines. (b) docs/expert-run-sheet.md lists every owed G-01/G-02 step with the exact command, kept true by tests/test_expert_run_sheet.py (PR #574, merge 263c989). seen: gate 1913 OK (skipped=4) on main 812ab89; all synthetic, LLM-built. Next is (c): residuals the rehearsals exposed, first the missing G-02 exemplar-pool builder (todo-01 G-02.3), then g02_notes printing `next:` when incomplete, the unwarned ORIGINALS_JSONL placeholder, and the run sheet's Gaps section, stale after #575.

**R251 (2026-11-28):** D-009 item 2 (thin demo): a press outside the demo link dialog cancels it like Cancel (todo-06 FM-01 residual; PR #618, merge 6569039, reviewed head d934d33, independent review APPROVE; Claude lane, Codex usage-limited). seen: editor 355/355, gate 2021 OK (skipped=7) at head, jsdom only. R251/A2 (operator instruction: MinerU re-intake of the new 65-PDF readers-canon tree, counts only) cancelled: a host reboot (~11:14Z) killed it at intake step 6 after all 65 converted, with no report or PR; intake has no resume. Next owner: R252/A1 re-runs it at current main (operator ruling).

**R250 (2026-11-28):** D-009 item 2 (thin demo): the demo link dialog traps Tab/Shift+Tab among href, OK and Cancel, and Escape cancels from any of them (todo-06 FM-01 residual; PR #616, merge 8df8abb, reviewed head e6be982, independent review APPROVE; Claude lane, Codex probe gave no output). seen: editor 351/351, gate 2021 OK (skipped=7) at head, jsdom only; not yet tried in a real browser.

**R249 (2026-11-28):** D-009 item 2 (thin demo): Ctrl/Cmd+Shift+M switches the demo between rich and source view from anywhere, like the Source view button (todo-06 ED-04; PR #614, merge 8c9a83f, reviewed head 362d89f, independent review APPROVE; Claude lane, Codex usage-limited). seen: editor 344/344, gate 2021 OK (skipped=7) at head, jsdom only; not yet tried in a real browser.

**R248 (2026-11-28):** D-009 item 2 (thin demo): Mod-k in the demo opens an in-page link dialog and applies the href (todo-06 FM-01; PR #612, merge 5b2ae0b, reviewed head cef4d3c, independent review APPROVE; Claude lane, Codex usage-limited). seen: editor 340/340 and gate 2021 OK (skipped=4) at head, jsdom only; not yet tried in a real browser.

**R247 (2026-11-28):** D-009 item 1(c) residual: g02_draft warns on stderr over an empty session; the empty-pool residual was already fixed in R234 (PR #610, merge 5b6612a, reviewed head 1786645, Fable review D-014 APPROVE; Claude lane, Codex usage-limited). seen: gate 2021 OK at head; synthetic only.

**R246 (2026-11-28):** D-009 item 1(c) residual: a G-02 run over an empty session is never reported complete; the draft says INCOMPLETE run (PR #608, merge b218236, reviewed head 0eb3d3d, Fable review D-014 APPROVE; Claude lane, Codex usage-limited). seen: gate 2020 OK (skipped=4) on main b218236; synthetic only.

**R245 (2026-11-28):** D-009 item 1(c) residual: `g02_draft`'s A_vs_C `verdict_hint` now uses the expert's confirmed g02 threshold from the preregistration record, not the proposed 0.70; run-sheet 0.2 says the g02 threshold must be a bare rate in [0, 1] (PR #606, merge ca0a883, reviewed head d540a68, Fable review D-014 found the docs gap, planner fixed, re-review APPROVE; Claude lane, Codex usage-limited). seen: gate 2018 OK (skipped=7) at head; synthetic only. Residuals in todo-01 G-02.5.

**R244 (2026-11-28):** G-01.1 R243 residuals closed: `preregistration confirm` with a --root that is a file (or under one) exits 1 "cannot write ...: not a directory", not the overwrite refusal; temp cleanup errors never change the outcome; unsearchable parents stay a one-line error (PR #604, merge 0aebb4e, reviewed head 8bb3b0b, Fable review D-014 APPROVE after one fix; Claude lane, Codex usage-limited). seen: gate 2016 OK (skipped=7) at head; real chmod tests ran at uid 1000. No record created. Residuals in todo-01 G-01.1.

**R243 (2026-11-28):** G-01.1 R242 residuals closed: `preregistration confirm` publishes with a no-overwrite link (existing record, dangling symlink, concurrent writer -> exit 1), record mode 0644, OS errors one line exit 1; run-sheet placeholder quoted; README wording fixed (PR #602, merge 07a72c6, reviewed head 2e7bc07, Fable review D-014 APPROVE; Claude lane, Codex usage-limited). seen: gate 2011 OK (skipped=7) at head and on main; reviewer probed real read-only roots. No record created. Residuals in todo-01 G-01.1.

**R242 (2026-11-28):** D-009 item 3: `python -m experiments.preregistration confirm` writes the G-01/G-02 threshold record the expert used to hand-write (expert-run-sheet 0.2; Gaps bullet removed) (PR #600, merge 1754a93, reviewed head 3b9f2f3, Fable review D-014 APPROVE; Claude lane, Codex usage-limited). seen: gate 2006 OK (skipped=7) at head; reviewer reproduced exit codes by hand (synthetic, temp dirs). No record created; confirming stays [H]. Residuals in todo-01 G-01.1.

**R241 (2026-11-28):** D-009 item 3 again: `python -m experiments.legend_cvd suggest GENRE_JSON` proposes palettes that pass the CVD check in all four views, for the expert to choose from at MV-04 (expert-run-sheet step 0.3) (PR #598, merge 13cc03a, reviewed head afc79d8, independent review APPROVE; Claude lane, Codex usage-limited). seen: demo genre candidate 1 minima normal 22.18, protan 18.16, deutan 20.81, tritan 22.53 (synthetic, LLM-built). Residuals: suggest also accepts --min-delta-e nan; may return fewer than N, undocumented.

**R240 (2026-11-28):** D-009 items 1-2 had no agent-ready row (rest owed to operator/expert), so item 3: G-09.1 `experiments/legend_cvd.py` colour-blind legend check for the expert's MV-04 colour choice (PR #596, merge c7374d0, reviewed head b8c3647, independent review APPROVE; Claude lane, Codex usage-limited). seen: tests/test_legend_cvd.py 7 OK; run on examples/demo/genre.json: demo placeholder colours fail deutan/tritan at the proposed threshold 10.0 (synthetic, LLM-built palette). Detail in todo-01.

**R233 outcome (2026-11-27):** (c) first residual done: `experiments/g02_pool.py` writes the G-02 exemplar pool from training-split reports only; g02_notes prints its `pool:` line and passes the real path to g02_generate, and prints `pool:`/`next:` only when complete; the run sheet's 2.2 and Gaps are refreshed (PR #577, merge 6b08f04, reviewed head f4fe77b, Fable review D-014 APPROVE; Claude lane, Codex usage-limited). seen: gate 1921 OK (skipped=4) on main 6b08f04; synthetic, LLM-built. Operator inputs (2026-11-27): first intake over input/causeries and input/publications run separately on placeholder genres (R233/A2, counts only in todo-09 CO-12). The target genre is owed to the operator (dashboard `genre-target`). Next: ingest of encrypted PDFs that pypdf opens with an empty password and AES (`cryptography`), a magic-byte check for non-PDFs, then the remaining (c) residuals.

**R239 outcome (2026-11-28):** g02_generate placeholder note fixed for notes runs without `--sections-out` (PR #594, merge 3c103fc). Next: remaining G-02 (c) residuals are test-only polish; the critical path waits on operator rulings (local-llm, corpus-size).

**R238 outcome (2026-11-28):** AES PDFs ingest (PR #592, merge 56dbfae; `cryptography` pinned). seen: real ingest 18 of 19 publications converted (1 needs OCR), output/r238-ingest (private). Next: remaining G-02 (c) residuals; OCR stays unplanned.

**R237 outcome and diagnosing round (D-012, 2026-11-28):** the supervisor saw main unchanged across 3 rounds. Cause (lanes-failing, with executor-limit behind it): Codex is usage-limited until 2026-11-30 08:24 UTC, so lanes run on Claude; R237/A1 exited at once because a Claude lane cannot read the packet under the main checkout's `.agent-runs/` from its own worktree, and the two replacement lanes (packet text passed in the prompt) were still running each time a round ended. Nothing was blocked: both finished and merged this round after independent review, the run-sheet guard (PR #589, merge 2fe13cf) and the PDF magic-byte and empty-password handling (PR #590, merge a9e4a6d). seen: gate OK on main a9e4a6d; ingest over input/publications now converts 17 of 19 (14 before; private, counts only). Rule from here: a Claude lane gets its packet text inside its prompt. Detail in todo-01 (G-02 R237/A2) and todo-09 (R237/A3).

**Strategic re-rank (R195, 2026-11-26, D-014 strategic round):**

- **Observed:** two real texts appeared under `input/` (locally excluded from git) on 2026-11-26. No genre, corpus or confidentiality decision is recorded for them (CO-01 to CO-03 are `[H]`). Until the operator rules, agents run local tools over `input/` and read counts and statuses only; no agent, lane or PR reads or quotes the text (I9: agent models are remote).
- **Drift corrected:** R192 to R194 built pattern-model rows PT-01 to PT-04 on synthetic data. They are not dependencies of items 1-3, and "do not start the pattern model before G-01 returns" still stands. PT-05 and later PT rows wait.
- **Biggest reducible risk:** nothing on the G-01 path had ever touched real text or a real model. Order within item 1 is now: (a) whatever lets real input reach the expert in one step (CO-12 intake, MV-02 with the real embedder, a genre file for the real genre once the expert seeds MV-01); (b) real-run readiness of pre-labels and G-02 generation against a local LLM endpoint (none exists on this host: owed to the operator); (c) residuals of rows the real run exposes.
- **Takeoff duty:** each takeoff lists `input/` (names, sizes, dates only) and compares it with this section.
- **Sections (D-015, operator 2026-11-27, PR #520):** sections come from the best available headings; where a document has none, intake infers them, marks them as inferred with the method and shows them as provisional (CO-14). This settles the earlier design question about heading-less real texts; the expert's section types (MV-01/MV-03) stay the expert's call.
- **R210 diagnosing round (D-012, 2026-11-27):** R209 ran no lanes. Causes found: executor-limit (Codex probe still refuses until 2026-11-30 08:24 UTC), plus two the wait hid: operator PRs #520 (D-015) and #521 (gitignore `/input/`) were open and unmerged, and main's gate was red because `lane_cleanup` held the finished in-repo worktree `worktrees/r207-a1` as `foreign` (tool-broken). Acted: merged #520 (e22a547) and #521 (2df8c8a) after independent review; R210/A1 (PR #522, merge 66050f3, reviewed head 0690a65, Fable review D-014 APPROVE; Claude lane) makes `<root>/worktrees/<name>` a lane path under the usual hold rules. seen: `lane_cleanup --go` on main removed worktrees/r207-a1 and closed its tab; gate 1767 OK (skipped=4) at 86b8b03. Residuals: in-repo `busy`/`unpushed`/`open-pr` holds untested (shared code path); an empty `worktrees/` directory stays. R210/A3 delivered CO-14's first slice (todo-09). Claude lanes for product rows in D-009 order are the working harness until Codex returns (D-008).
- **R215 (2026-11-27):** two Claude lanes (Codex usage-limited until 2026-11-30 08:24 UTC): CO-14 correction hardening in intake (PR #538) and tested demo correction logic (PR #537), both merged after independent review; gate 1803 OK (skipped=4) and npm 333 pass on main e11b53c. Next: the expert corrects the 7 inferred boundaries in the demo.
- **R218 (2026-11-27):** one Claude lane (Codex usage-limited): g01_draft reports unwritable or unresolvable output paths as exit 2 naming the OS error, no traceback (PR #544, Fable review D-014), merged; gate OK (skipped=4) on main 5a63c0c. Residual: a failed .md write can leave a lone new .json; detail in todo-09 under the g01_draft rows.
- **R220 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): g01_draft redraft keeps the prior file's permission bits (also read-only priors), backs up non-regular priors, names a stranded .bak and cleans temps on any exception (PR #548, Fable review D-014 found a read-only-prior regression, fixed before merge), merged; gate OK (skipped=4) on main f4de799. Residuals in todo-09.
- **R227 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): CO-07 `boilerplate review` lists flags for the expert and intake next_steps names it when flags > 0 (PR #562, merge d235ac0, reviewed head ed4336f, independent review APPROVE), merged; gate 1846 OK (skipped=4) on main. Partial until the expert uses it on the real corpus. Detail in todo-09.
- **R230 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): AN-07 `repair_tail()` fsyncs the parent directory after the sidecar fsync and before truncation; on failure the store is untouched and the sidecar kept (PR #568, merge 6c10aef, reviewed head f19d073, independent review APPROVE), merged; gate 1862 OK (skipped=4) on main. Closes the R229 dir-fsync residual. Detail in todo-09.
- **R229 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): AN-07 `AnnotationStore.repair_tail()` + `repair` CLI move a torn last line to a sidecar and truncate so appends resume (PR #566, merge 4a22599, reviewed head 9a0ef84, independent review APPROVE), merged; gate 1860 OK (skipped=4) on main. Closes the R76 "no repair tool" residual; dir-fsync residual in todo-09.
- **R228 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): `boilerplate review` input checks reject JSON booleans and nested-JSON RecursionError (PR #564, merge b7bdb8d, reviewed head ad9eab5, independent review APPROVE), merged; gate 1848 OK (skipped=4) on main. Closes R227 residuals; CO-07 stays partial until the expert uses it. Detail in todo-09.
- **R226 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): intake runs CO-07 boilerplate detection as a `boilerplate` step, private OUT/boilerplate.json, counts only in the report (PR #560, merge 4fc7390, reviewed head 38a03b2, independent review APPROVE), merged; gate 1841 OK (skipped=4) on main. Stays partial until intake runs over the real corpus. Detail in todo-09.
- **R225 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): g01_draft refuses a NUL byte in any input path argument as exit 2 before reading inputs (PR #558, merge 584c493, reviewed head eae6aa3, Fable review D-014 APPROVE), merged; gate OK (skipped=4) on main. Detail in todo-09.
- **R224 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): g01_draft refuses a NUL byte in `--out` as exit 2 before any write (PR #556, merge 05d777b, reviewed head e636b1b, Fable review D-014 APPROVE), merged; gate OK (skipped=4) on main. Detail in todo-09.
- **R223 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): g01_draft refuses an `--out` ending in a separator or naming a directory (exit 2, stem rule) before any write (PR #554, merge c1e240f, reviewed head 2654fb8; Fable review D-014 found is_dir OS errors escaping as tracebacks, planner fixed before merge), merged; gate 1834 OK (skipped=4) on main. Detail in todo-09.
- **R222 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): CO-13 `genre_scaffold check` flags only scaffold markers, not any value containing "TODO" (PR #552, merge 3d9dc92, independent review APPROVE), merged; gate OK (skipped=4) on main. Detail in todo-09.
- **R221 (2026-11-27):** one Claude lane (Codex re-probed: usage-limited until 2026-11-30 08:24 UTC): `lane_cleanup` now reports orphan lane directories (unregistered `<root>-rN-xN` siblings and `<root>/worktrees/<name>`) as `orphan <path>: unregistered directory, not removed`, never touching them (PR #550, merge ba74a58, reviewed head 7f6b02e; Fable review D-014 found containers such as `-results` misreported, planner fixed before merge). seen: `lane_cleanup --go` on main ba74a58 reported r140-a1 and r215-a2 as orphans and released r221-a1; gate 1828 OK (skipped=4). Residuals: non-round sibling names (`<root>-wt-*`) and orphans inside `-lanes`/`-worktrees` containers are not scanned; a remove killed at 600s shows as orphan only on the next run; docstrings say "lane path" broadly; test swaps module ROOT via globals(). Orphan recovery stays with the operator.
- **R219 (2026-11-27):** one Claude lane (Codex usage-limited until 2026-11-30 08:24 UTC, re-probed): g01_draft writes its .json/.md pair all-or-nothing and names the failing path (PR #546, Fable review D-014), merged; gate OK (skipped=4) on main 81ff266. Residuals: file mode reset, double-fault .bak, non-OSError temp leak; detail in todo-09.
- **R217 (2026-11-27):** one Claude lane (Codex usage-limited): g01_draft refuses symlink loops in non-leaf output components on any Python (PR #542, Fable review D-014), merged; gate 1807 OK (skipped=4) on main 34f3bcc. Closes the R214 residual; detail in todo-09 under the g01_draft rows.
- **R214 (2026-11-27):** two Claude lanes: CO-14 (c) expert section correction replacing the inference, demo line numbering as splitlines() (PR #535), and g01_draft exits 2 on a symlink loop and resolves RESULTS_DIR (PR #534, Fable review D-014), both merged after independent review; gate 1802 OK (skipped=4) and npm 329 pass on main 3711bb5. Residual (#534 review): on Python 3.13+ a loop in a non-leaf output component is not caught by `_resolve` and tracebacks at mkdir (nothing written; venv is 3.12). Next: the expert corrects the 7 inferred boundaries in the demo.
- **R213 (2026-11-27):** two Claude lanes: CO-14 demo shows inferred sections as provisional badges (PR #532) and g01_draft refuses leaf symlinks into experiments/results (PR #531, Fable review), both merged after independent review; gate OK (skipped=4) on main b3931b8. Next: the expert opens the demo to judge the 7 inferred boundaries.
- **R212 (2026-11-27):** two Claude lanes: CO-14 semantic topic shift with the real embedder (PR #529) and hermetic g01 draft tests (PR #528, cause: cross-checkout import), both merged after independent review. Finding: with bge-m3 the real heading-less text now gets 7 provisional `topic_shift_embedding` sections (counts only; expert has not judged them).
- **R211 (2026-11-27):** two Claude lanes on CO-14 (todo-09): topic_shift inference (PR #526) and inferred sections as sampling strata (PR #525), both merged after independent review; gate 1783 OK (skipped=4) on main bb7028d. Finding: on the real heading-less text no method yet infers sections, so sampling there stays one `unknown` stratum.
- **Loop tooling:** #480 residuals F1 to F5 were fixed in R197 (PR #494, merge 783ee76; Fable review D-014). A failed strong-model start now falls back to the default model on both diagnosing and strategic rounds; trials never touch strategic.json; a non-finite or future `at` counts as absent; `[supervisor] strong_model` is configurable. F6: no code assumes contiguous decision numbers (D-013 gap is docs only). Residuals: the fallback retries in the same pane after a failure of unknown kind (Herdr behaviour unverified); a non-string strong_model is ignored without a log; main() wiring untested; not yet run live (takes effect at the next supervisor restart). R198 (PR #496, merge 5bc32d4, Fable review D-014): an invalid or empty `strong_model` now warns on stderr and uses the default; a test drives main() to the strategic start command. Residuals: the warning repeats on every subcommand; a non-table `[supervisor]` still crashes (pre-existing); diagnose path through main() untested. R199/A2 (PR #500, merge 824ee3c, reviewed head 22780dd, Fable review D-014; Claude lane, Codex usage-limited): a non-table `[supervisor]` warns once and uses defaults; config warnings print once per process. seen: gate 1732 OK (skipped=7) at head; reviewer exercised status/--help with `supervisor = "x"`. Residuals: permission_mode not type-checked. R200/A1 (PR #503, merge adf354c, reviewed head fed68ab, Fable review D-014; Claude lane, Codex usage-limited): a non-table `[supervisor]` no longer crashes lane_cleanup.lane_prefix and a non-table `[project]` uses defaults with one warning in round_supervisor; supervisor tests clear `_WARNED` in setUp. seen: gate 1738 OK at merged main; reviewer imported round_supervisor with malformed configs (BRANCH main, no traceback). Residuals: merge_guard.py:42 same crash shape on non-table `[project]` (operator-only file, D-010); lane_prefix does not catch TOMLDecodeError on an invalid config.toml; BRANCH import-time path tested only through project_section(). R201/A1 (PR #505, merge 3b8c4fe, reviewed head 396ed69, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): lane_prefix treats an invalid config.toml (TOMLDecodeError) like a missing one; a non-string or empty `[supervisor] permission_mode` warns once and uses "auto". seen: gate 1740 OK at merged main; reviewer ran lane_prefix on invalid TOML and imported round_supervisor with bad permission_mode values. Residuals: a whitespace-only permission_mode passes unwarned; invalid UTF-8 in config.toml (UnicodeDecodeError) still tracebacks in lane_prefix and round_supervisor; permission-mode test calls permission_args() directly, not the start command. Intake re-run R201 (planner, counts only, private input/): exit 0, 2 documents ok, 179 sentences, 1 flagged no_headings, 98 drawn of 300 requested in 1 stratum (R195 reported 180 sentences and 40 drawn; difference unexplained). R203/A1 (PR #509, merge 83d2dc9, reviewed head 9b195ad, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): a whitespace-only `permission_mode` warns once and uses "auto"; invalid UTF-8 in config.toml is treated as missing in lane_prefix and round_supervisor.project_config. seen: gate 1744 OK (skipped=7) at head; reviewer exercised both by hand. Residuals: a padded valid mode (" auto ") passes unstripped; warning text still says "non-empty"; merge_guard.py same unguarded load (operator-only, D-010). R204/A1 (PR #511, merge 5ba8248, reviewed head e42ece1, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): a padded permission_mode is stripped (" auto " -> "auto"); the warning says "non-blank". seen: gate 1744 OK (skipped=4) at merged main; reviewer probed padded, tab/newline and invalid values by hand. Residuals: test pads only to the default "auto"; mode values not validated against known modes; import-time PERMISSION_ARGS path untested. R216/A1 (PR #540, merge a9b8ec7, reviewed head 1fd068f, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): lane_cleanup's `git worktree remove` gets a 600s timeout (other commands keep 120s) and a timeout is reported as `remove timed out after 600s`. seen: gate 1805 OK (skipped=4) at merged main; reviewer probed the real _run timeout. Residuals: a remove killed at 600s can still leave git unregistered with the directory on disk (R215 symptom, no recovery); timeout detected by output prefix; Run type loosened to Callable[...].

```
Track R (expert)                          Track E (agents, start now)
────────────────                          ───────────────────────────
choose genre, select corpus  (todo-09)    harness, gate registry      (todo-01, 08)
        ↓                                 document model              (todo-03)
move inventory + legend      (todo-09)    corpus ingestion, annot. tool (todo-09)
        ↓                                 embedding service, cache    (todo-02)
annotate ~300 sentences                   editor, app shell           (todo-06)
        ↓
G-01 ── fails twice ──► STOP
  │ passes
  ↓
G-02 ── fails ──► stage 2 needs fine-tuning; stage 1 continues
  │ passes
  ↓
pattern model (todo-04) ─► overlays (todo-05) ─► two-layer live analysis
  ↓
proposals + edit log (todo-07)   ◄── Stage 1 complete
  ↓
automatic drafting ─► fine-tuning (todo-07)   ◄── Stage 2
```

If G-01 fails, the Track E work on the document model and editor is still a usable Markdown editor, and nothing else is lost.

---

## Invariants

| # | Invariant | Enforcement |
|---|---|---|
| I1 | Markdown is the only source of truth | Round-trip test suite |
| I2 | No embedding comparison across granularity levels | Level-tagged types + lint |
| I3 | The colour legend is fixed per genre | Stored in the genre file, never computed |
| I4 | Every signal carries confidence, method and layer | Required type fields |
| I5 | No edit applied and no draft finalized without a user action | No such code path |
| I6 | Ungated capabilities stay behind flags | CI gate check |
| I7 | Every expert change to machine text is logged, locally | Edit-log hook + test |
| I8 | Pattern fit is never presented as correctness | Naming lint + method text |
| I9 | Reports and corpus stay local by default | Network guard |

---

## What changed from revision 1

| Was | Is now |
|---|---|
| Topic colorization of one document as the centrepiece | Pattern model of a genre, learned from a corpus |
| Continuous colour projection | Fixed legend, one colour per move |
| Embeddings as the only analysis | Fast embedding layer + slow LLM layer, with distillation |
| Fatal gate E-01 on topic colours | Fatal gates G-01 (moves) and G-02 (steering) |
| Hand-annotated corpus before any test | LLM labels at scale, expert annotation as validation |
| Word-level attribution | Dropped |
| Edit proposals only | Proposals, edit log, automatic drafting, fine-tuning |
| One undifferentiated task list | Every task marked agent-executable or human-gated |

---

## Immediate next actions

**Expert (Track R):**

1. `todo-09` CO-01 to CO-03: choose the genre, select the reference reports, decide confidentiality handling.
2. `todo-09` MV-01: write the seed list of moves.
3. `todo-01` G-01.1 and G-02.1: confirm or change the proposed thresholds.

**Agents (Track E), in parallel:**

1. `todo-01` X-00 to X-04 and `todo-08` EV-01 to EV-05: harness and gate registry.
2. `todo-03` DM-01 to DM-06: Markdown round-trip.
3. `todo-09` CO-04, AN-01: ingestion and annotation tool, so they are ready when the corpus is.
4. `todo-02` SV-01 to SV-05, `todo-06` ED-01 to ED-05: service and editor foundations.

**Do not start the pattern model (`todo-04`) before G-01 returns.**
