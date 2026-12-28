"""Tests for scripts/build_dev_log.py (LP-18, D-111, D-113 & D-113 Addendum)."""

from __future__ import annotations

import ast
import contextlib
import datetime
import functools
import hashlib
import html
import inspect
import itertools
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE_DIR = pathlib.Path("/work/reviewserver/templates/report")
BUILDER_SRC = REPO_ROOT / "scripts" / "build_dev_log.py"

# --- What the tests read (D-123 item 6) -------------------------------------------------------
# `DOCS` is a pinned docs state built by `setUpModule` in a temporary directory, without `.git`.
# Every assertion about what the page says runs on it or on a mutated copy of it. What moves on
# `main` is synthetic there: `docs/todo.md`, `docs/decisions.md`, the rows with their checkboxes
# and the freeze records. The results records the builder's catalog names are copied from the
# checkout; they are records of finished, audited runs.
# `REPO_ROOT` (the live checkout) is read only where a test needs the repository itself, and in
# `test_live_build_holds_what_stays_true_when_main_moves`, which asserts nothing that a later
# merge of a result, a row note or a decision could change. `test_live_docs_are_read_only_where_
# allowed` keeps it so. It reads this file for every way of naming the live checkout, and
# `_watch_live_root` records three things at run time, whatever a path was called (`tearDown`
# fails the test that did it): a docs reader of the builder called with a path inside the live
# checkout; a file opened or a directory listed below the live docs by anything in this process
# (a copy being made, a symlinked folder, a private function of the builder); and a child
# process whose command line reads them (the builder without a root of its own, git, a path, or
# one of these inside `os.system`, `bash -c` or `python -c`). `_child_reads_live` names its limits.
DOCS = pathlib.Path("/nonexistent/dev-log-fixture-not-built")
_FIXTURE_TMP: tempfile.TemporaryDirectory[str] | None = None

FIXTURE_COVERS = "VF-09"
FIXTURE_IN_PROGRESS = 5
FIXTURE_POINTER = (
    f"BM-02/06/07/08/09 &amp; OOD-01/02/04/05/06/07/08 &amp; MV-42–MV-123/125/126/127/128/130/131/132/133/134/135/136/137/138/139/141/142/143/144/145/146/147/148/149/150/151/152/153/154 audited; {FIXTURE_IN_PROGRESS} rows in progress, no figures; OOD-03 deferred"
)
FIXTURE_SCHEME = (
    " frozen by the operator (D-161): eight roles, eight marks to train and one, certainty, found by a word list."
    " That fixes the wording, not its quality: no person has checked its labels on a sentence, and two LLMs agree weakly on two roles."
)
NOT_FROZEN = " The label scheme is not frozen yet."
# The same line once a later decision has added MV-136's mark.
FIXTURE_SCHEME_ADDED = FIXTURE_SCHEME.replace("eight marks to train", "nine marks to train").replace(
    "found by a word list.", "found by a word list; a mark for stated limitations was added (D-170)."
)
FIXTURE_NEXT = (
    " 0/12 gates read passed."
    " Frozen, Step 2 not yet recorded: OOD-11."
    " No record yet: BM-10, MV-124, MV-129, OOD-09."
)

# The tests that may read the live checkout, and why.
_LIVE_ROOT_TESTS = {
    "test_backlog_history_git_extraction_and_no_git_fallback": "git history of the checkout: shape only",
    "test_live_build_holds_what_stays_true_when_main_moves": "the live invariants",
    "test_live_docs_are_read_only_where_allowed": "the guard proves that it sees such a read",
}
# The docs readers of the builder are found, not listed: every function of it with a
# `pathlib.Path` parameter (`_docs_readers`), so a new one is watched from the day it is written.
# These three take a path and read no docs, each for the reason given.
_NOT_DOCS_READERS = {
    "validate_output_dir": "decides where the page may be written; its git calls hand out no file content",
    "_find_git_root": "looks for `.git` above an output directory",
    "_sha256": "hashes a template asset or a written page",
}
# What the builder reads of a checkout. A file opened or a directory listed below these, in the
# live checkout, is a read of the live docs.
_LIVE_DOC_DIRS = ("docs", "experiments/results")
# git subcommands that hand out neither file content nor history.
_GIT_NO_CONTENT = frozenset({"check-ignore", "ls-files", "rev-parse"})
# git subcommands that read the repository named in their arguments, wherever they are started.
_GIT_READS_ITS_ARGUMENT = frozenset({"clone", "init", "ls-remote"})
_LIVE_READS: list[str] = []
_UNWATCHED: dict[str, object] = {}
# State of the recorder: `on` between `setUp` and `tearDown` of a test, `live` the resolved live
# checkout, `hooked` once the audit hook is installed (a hook cannot be removed, so it is
# installed once and does nothing while `on` is false).
_WATCH: dict[str, object] = {"on": False, "live": "", "hooked": False}

_FIXTURE_TODO = """# TODO (fixture)

## Subsystem documents

| Doc | Subsystem | Tasks | `[A]` | `[H]` | `[A→H]` | Done |
|---|---|---|---|---|---|---|
| `todo-01-experiments.md` | Gates | 100 | 70 | 20 | 10 | 40 |
| `todo-09-corpus.md` | Corpus | 400 | 350 | 30 | 20 | 160 |
| **Total** | | **500** | **420** | **50** | **30** | **200** |

## Phase progress

| Phase | Track R | Track E | Exit criterion | Status |
|---|---|---|---|---|
| **0** | Kill test | Editor shell | The gates read | open |

## Gate status

| Gate | Question | Blocks | Status |
|---|---|---|---|
| **G-01** | Are the dimensions measurable? | everything | ☐ run, not passed (provisional) |
| **G-02** | Do exemplars steer output? | proposals | ☐ no run; paused |
| G-03 | Embedding model | model default | ☐ |
| G-04 | Fast layer | live results | ☐ |
| G-05 | Structure model | move flags | ☐ |
| G-06 | Register fit | register flags | ☐ |
| G-07 | Support mapping | claim flags | ☐ |
| G-08 | Meaning preservation | proposal filtering | ☐ |
| G-09 | Overlay legibility | text tinting | ☐ |
| G-10 | Fine-tuning | fine-tuned model | ☐ |
| G-11 | Topic overlay | topic overlay | ☐ |
| G-12 | Category structure | category layer | queued |

## Critical path

**DeepSeek spend on this line (D-094, amended by D-117: total cap raised `$20 -> $50` USD, no run starts whose cap could bring it above `$48` USD; public open-license text ONLY per I9): 3.41 USD after the fixture runs** (fixture). **Counted apart from this cap:** the outside judges of MV-132, `1.25` USD (D-146), and the Claude judge's key, `4.50` of `100` USD (D-147, MV-133).

**Standing since 2026-12-15 (D-110, D-111):** Fixture standing line.

**Service hardening (fixture):** `LY-09`/`LY-11` handler `FastPath.forget_sections` (`PR #1995`), `SV-02`/`CA-01` batched LMDB & `CacheStats.evictions` (`PR #1998`), and `DS-01` label-store locking & `0o600`/`O_NOFOLLOW` hardening (`PR #2001`).

## Recent progress

- **R313, part 300 (2026-12-18, fixture round):** Fixture part.
"""

# The decision that freezes the label scheme, in the form of its lines the page rests on.
_FIXTURE_FREEZE = """
## D-161 — The label scheme is frozen: eight roles in wording M, seven trained marks (2026-12-20, operator ruling "As recommended", fixture)

- **In force from this decision:** the scheme is frozen: the eight roles in wording M; the seven trained marks in their present wording (`signposting_or_metadiscourse`, `quantified`, `comparative_or_contrastive`, `hedged`, `cites_source`, `causal_or_explanatory`, `evaluative`); `states_own_conclusion` in MV-128's wording; `epistemic_certainty` found by the fixed word list of D-152 and not trained; no `scope_or_limitation`. A later change of any wording needs the operator.
- **What this is and is not:** one person accepted definitions with examples. No person has checked a label on a sentence. The agreement figures stay as reported, with "weak" beside the two roles of D-151.
"""

# The rulings the readers of MV-127 and of the scheme want stand first, so D-123 stays the last of the file.
_FIXTURE_DECISIONS = """# Decisions (fixture)

## D-151 — Background and compare-or-contrast are accepted into the scheme as they stand (2026-12-19, operator ruling)

- **Operator's words:** fixture.

## D-152 — The definition round has ended (2026-12-19, planner)

- **Why M, said openly:** it removes two contradictions, adds rules and passes every bar. Not shown to agree better.
""" + _FIXTURE_FREEZE + """
## D-167 — The limitation idea goes on in another form: a short page where the operator says what counts as a limitation (MV-139), then one test (MV-140) (2026-12-20, operator ruling, fixture)

- **The ruling:** D-165 stands: the sentence mark `states_a_limitation` stays dropped. The scheme of D-161 is unchanged.

## D-168 — MV-140 is not run as drafted: the operator's page answers decide whether it runs at all, and then agreement alone is tested first (2026-12-20, planner, fixture)

- **Decided, before any answer on the page exists:** fixture.

## D-191 — Formalize G-04, keep G-01 provisional while unblocking downstream gates, advance G-05 (C1), and standing delegation to proceed with recommended routing options without waiting (2026-12-24, operator ruling, fixture)

- **Decided — `G-01`/`G-04`/`G-05` (`A + B1 + C1`):**
  1. **Option A (`G-04` formalization):** Confirm `G-04`'s visibility policy (`<= 10%` immediate, `10%–30%` confidence cutoff, `> 30%` hide; `states_own_conclusion` uses threshold `0.50`, where locked `test_half` error is `9.88% <= 10%`).
  2. **Option B1 (`G-01` disposition):** Keep `experiments/results/G-01.md` as `run, not passed` (provisional) and explicitly **unblock formal `G-04`, `G-03`, and `G-05` runs** under `D-039`/`D-161`.
  3. **Option C1 (`G-05` advancement):** Advance `G-05` under the re-scoped `D-190` Option C1 bar (`P >= 0.80, FF <= 0.50/doc, R ~ 0.14–0.28`) toward `G-05.3` (`20` real-draft flags review page) and `G-05.4`.
- **Decided — Standing delegation for similar future routing/brief decisions:** **do not park the loop in `wait (operator-ruling)`**.
- **Decided — Burning mode & model distillation priority (operator directive, 2026-12-24):**
  7. **Burning mode (no new discovery widening):** Stop adding new exploratory `MV-*` rows.
  8. **Shortest path to live model distillation:** Prioritize closing `G-04` formalization and burning through `PT-01`–`PT-05`, `LY-01`–`LY-08`, and `DS-03`/`DS-04`.

## D-192 — Post-distillation signal roadmap: fluff/conciseness, move-budget pacing, cross-section consistency, and Stage-2 source-coverage (2026-12-24, operator ruling, fixture)

- **Sequencing rule (respects D-191 burning mode):**
  - **Do NOT interrupt or widen** the current `D-191` burning-mode critical path.
  - Once `G-04` and core distillation/live-layer wiring land, build and validate these four local (`$0`, offline I9, diagnostic-only I8) signals in order:
    1. **Fluff / Conciseness / Information Density + Move-Budget & Length Pacing (first):** fixture.
    2. **Cross-Section Numerical & Factual Consistency (second):** fixture.
    3. **Source-Coverage / Omission Check (third, when Stage-2 drafting `AD-*` begins):** fixture.

## D-193 — Gate G-03 passed (`BAAI/bge-m3` independent sentences + `128`-dim PCA index; cold-load caveat accepted) (2026-12-24, operator ruling, fixture)

- **Operator's words:** "as recommended" (accepting `pass G-03` with the one-time cold-load caveat).
- **Decided:**
  1. **Gate `G-03` reads `passed`** in `experiments/results/G-03.md`: keep `BAAI/bge-m3` independent sentence embeddings (`1024`-dim full, `128`-dim PCA for the `EX-01` exemplar index) and drop alternative encoders (`Qwen3-Embedding-0.6B`, `modernbert-embed-base`), contextual prefix, late chunking, ZCA whitening, and all-but-the-top (`BM-06`–`BM-09`, `MV-137`).
  2. **Cold-load caveat accepted:** Warm RTX 3090 latency (`0.1987 s/1k` words, p95 `0.3270 s/1k`) and first forward pass (`1.7067 s/1k`) are both well under `2.0 s/1k`; the one-time model weight load (`17.2887 s`, total `18.9955 s`) is accepted for a persistent embedding service (`EM-*`).
  3. **Operator-authorized merge (`D-002`/`D-010`):** fixture.

## D-194 — Repetition signal surfaces repeated pairs objectively; do not judge intentionality vs redundancy (2026-12-25, operator ruling, fixture)

- **Decided:**
  1. **Objective repetition surfacing only:** fixture.
  2. **Backlog & gate reconciliation (`RD-02`, `G-04.5`, `G-04`):**
     - Close/supersede `RD-02` as out of scope by operator ruling.
     - Operator direct observation on `g04-5-redundancy-r313-v2` satisfies `G-04.5` as an operator touchpoint.

## D-195 — Park Gate G-05 (sequence-fit alarms) until definitions are sharpened; focus 100% on G-04 → live distillation → D-192 concrete signals (2026-12-25, operator ruling, fixture)

- **Decided:**
  1. **Park `G-05` & `G-05.3`:** Stop spending rounds or review pages on `G-05` sequence-fit alarms until their definitions are sharpened later.
  2. **100% burning-mode focus:** Put full priority on closing **`G-04`** (`D-194`), wiring live distillation & two-layer analysis (`PT-01`–`PT-05`, `LY-01`–`LY-08`, `DS-03`/`DS-04`), and then executing **`D-192`**'s concrete diagnostic signals.

## D-196 — Claim plain model names and unload without a lease of its own (2026-12-25, operator ruling, fixture)

- **Decided:**
  1. **Plain claims:** every lane claims `llm=<model>` and sends requests to the id in `$GQ_MODEL`.
  2. **Unload without a lease:** unload inside the run's own lease with `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`.

## D-197 — Strictly objective, descriptive signal labels across D-192 P1 and the workbench; no judgmental labels (2026-12-25, operator ruling, fixture)

- **Decided:**
  1. **Operator validation of `D-192` P1 findings:** The operator confirmed the underlying detections on `d192-fluff-r313` are valid.
  2. **Workbench-wide non-directive principle (extends D-194 & invariant I8):** Highlights and signals surface **objective, descriptive observations** — never judgmental labels and never imperatives.

## D-198 — Paired review pages and paired overlays must show both segments together without scrolling back and forth (2026-12-25, operator ruling, fixture)

- **Decided:**
  1. **Both paired segments visible together:** The margin bubble beside the highlighted segment must display **both paired segments together** so the reviewer never has to scroll back and forth.
  2. **Rebuild `d192-consistency-r313`:** Rebuild `D-192` P2's review page (`service/review_consistency.py` -> `d192-consistency-r313-v2`) with both paired segments shown together.

## D-199 — Paired cross-section reviews must use a proper side-by-side layout with full segment context and in-place highlights (2026-12-25, operator ruling, fixture; supersedes D-198's bubble-quote layout for cross-section pairs under D-080 and D-197)

- **Decided:**
  1. **Side-by-side full-segment context:** Paired cross-section reviews must use a proper **side-by-side** layout built from the shared `reviewserver` templates (`/work/reviewserver/templates/` without forking, per `D-080`), showing the **full surrounding paragraph/section segment** on both left and right columns with the matched/conflicting sentence highlighted in place on each side.
  2. **Rebuild `d192-consistency-r313` as `v3`:** Rebuild `D-192` P2's consistency review (`service/review_consistency.py` -> `d192-consistency-r313-v3`) on the shared side-by-side comparison template with strictly objective, non-directive labels per `D-197`.

## D-200 — Stop micro-pilot churn, cap concurrent lanes to 3, shift burning mode to Stage-1 Workbench UI (`todo-05`/`todo-06`), unblock `D-199` v3, and refresh `LP-18` (2026-12-26, operator ruling, fixture)

- **Decided:**
  1. **Stop micro-pilot churn & cap active carried lanes to 3:** Keep at most **3 active carried lanes** at a time.
  2. **Amend `D-050`/`D-056` — Stage-1 Workbench UI (`todo-05` + `todo-06`) is now primary burning-mode track:** Now that `G-03` and `G-04` are `passed` and the live loopback server runs at `< 100 ms` e2e (`PR #1877`), Stage-1 Workbench UI (`todo-05`, `todo-06`) may run as the primary track.
  3. **Unblock `D-199` (`d192-consistency-r313-v3`):** `/work/reviewserver/templates/diff-review/` already exists on disk; build `d192-consistency-r313-v3` side-by-side.
  4. **Refresh `LP-18` dev-log (`D-122`):** Catch `embed-write-log` up from `D-198` to the current state.

## D-201 — Train a clean public-only Hugging Face checkpoint (`ModernBERT-large` 9-head move & mark tagger) strictly on open-license arXiv + Gutenberg papers with an unbiased model card (2026-12-26, operator ruling, fixture)

- **Decided:**
  1. **Zero private data (strict isolation):** Train, calibrate, and evaluate strictly on open-license public documents (arXiv + Gutenberg).
  2. **Model & recipe (`D-161` / `MV-135`):** Train the section-aware 9-head `ModernBERT-large` move & mark tagger.
  3. **Unbiased Hugging Face package (local only — never auto-push):** Bundle the Gemma attribution `NOTICE`, Terms of Use, and Prohibited Use Policy.

## D-202 — Apache-2.0-first teacher selection for the D-201 public-only HF checkpoint (`qwen3.8-27b-hq` + single-3090 Apache-2.0 partner; Gemma + NOTICE fallback) (2026-12-26, operator ruling, fixture)

- **Decided:**
  1. **Apache-2.0-first quick teacher screen:** Pair `qwen3.8-27b-hq` with `ministral-3-14b` and `granite-4.1-30b`.
  2. **Pure Apache-2.0 release if bar clears:** Clear `role κ >= 0.55`.
  3. **Gemma fallback only if neither Apache-2.0 pair clears:** Fall back to `gemma-26b` + `qwen3.8-27b-hq` with bundled `NOTICE`.
  4. **P0 top priority & target deadline (`2026-12-28`):** Now **#1 P0 priority** targeting **2026-12-28**.

## D-203 — Static scroll-folding model showcase webpage on `reviewserver` (`embed-write-demo`) illustrating roles & marks on public sample text (2026-12-26, operator ruling, fixture)

- **Decided:**
  1. **Static showcase page (`output/showcase/` → `/work/reviewserver/bin/review link embed-write-demo`):** Self-contained static scroll-folding model showcase on open-license public sample text.
  2. **Non-directive & honest provenance (`D-197`, `I8`):** Strictly descriptive, non-directive labels.
  3. **Chromium-verified:** Desktop & mobile (`1440x900`, `390x844`).

## D-204 — Dual-GPU local `gpt-oss-120b` (Apache-2.0) teacher upgrade for the `D-201` public-only HF checkpoint, keeping `A814` Gemma+Qwen labels as instant `2026-12-28` fallback (2026-12-26, operator ruling, fixture)

- **Decided:**
  1. Quick dual-GPU `gpt-oss-120b` screen against `qwen3.8-27b-hq`.
  2. Instant fallback to `gemma-26b` + `qwen3.8-27b-hq` with bundled Gemma `NOTICE`/Terms.

## D-205 — `embed-write-demo` must overlay the original arXiv paper PDF as-is with non-reflowing color highlights and left/right side-margin labels (2026-12-26, operator ruling, fixture)

- **Decided:**
  1. Render original open-license (CC-BY) arXiv paper PDF as-is with zero copied paper prose and `0 px` layout reflow.
  2. Left/right side-margin labels with `D-197`/`I8` compliance.

## D-206 — Two bounded advisory `gemini-4-carbon-high` design runs: (1) pre-training HF recipe after `A818`, (2) post-release live fast-path & `D-192` contract (2026-12-26, operator ruling, fixture)

- **Decided:**
  1. **Advisory Run #1:** Pre-training `ModernBERT-large` 9-head HF recipe (`2026-12-28` target).
  2. **Advisory Run #2:** Post-release live fast-path & `D-192` contract (`D-197`, `I8`).

## D-207 — Polish `embed-write-demo` PDF overlay: compact header, full-paper coverage (fix blank Page 3), permissive demo cutoff, and column-side role+mark margins (2026-12-26, operator ruling, fixture)

- **Decided:**
  1. Compact header (`arXiv:2612.21702v2 · CC BY 4.0`) with collapsed `Details` toggle.
  2. Full-paper prose coverage across all body pages and column-side margins.

## D-208 — Add a collapsible `Legend` toggle to `embed-write-demo` describing each rhetorical role and discourse mark (2026-12-26, operator ruling, fixture)

- **Decided:**
  1. Add a compact collapsible `Legend` toggle describing each role and mark (`D-197`, `I8`), Chromium-verified at `1440×900` and `390×844`.

## D-209 — Claim `gpu.a2000:6GB` (or `gpu.a2000:1`) for `< 10 GB` GPU jobs; reserve `gpu.3090` for `> 10 GB` training or explicit 3090 benchmarks (2026-12-27, lean tooling ruling, fixture)

- **Decided:**
  1. Default `< 10 GB` GPU jobs to `gpu.a2000:6GB`.
  2. Reserve `gpu.3090` for `> 10 GB` training or explicit 3090 benchmarks.

## D-210 — Enforce `D-200` priority order: Stage-1 Workbench app-shell & closing wired `[ ]` rows first; keep valuable backlog items intact but defer exploratory pilots/ablations/replays (2026-12-27, operator ruling, fixture)

- **Decided:**
  1. Do NOT remove valuable items from the backlog; keep valuable backlog items intact.
  2. Priority #1: close wired Stage-1 Workbench rows & keep `LP-18` current.
  3. Defer exploratory pilots while Stage-1 Workbench delivery finishes.

## D-111 — A static development log (2026-12-15)

- **Ruling:** A static log on the review hub.

## D-113 — TL;DR in academic style (2026-12-15)

- **Ruling:** Short, plain, with synthetic examples.

## D-117 — Cloud cap (2026-12-16)

- **Ruling:** The cap is raised.

## D-118 — Rescue wave (2026-12-17)

- **Decided:** Rescue runs first.

## D-122 — The development log is kept up to date (2026-12-18)

- **Operator's words:** "Ensure log is kept up to date when things progress."

## D-123 — How frozen runs are started (2026-12-18)

- **Decided:** A freeze runs from the tree it pinned.
"""

# The audit of OOD-07 stands in its row alone, in the form of the line the page rests on.
_FIXTURE_OOD07_AUDIT = (
    "  - partial (**step 1 merged**: independent D-034 review on `claude-opus-5-5` `ready-with-nits` `issuecomment-1`): fixture.\n"
    "  - **done** (fixture lane; D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-2`, fixture): "
    "**\"the cut-off holds\"** for Gemma's paraphrases: recall `0.9375` (`225` of `240`) at the unchanged `5.5625`.\n"
)
# So does the audit of MV-134.
_FIXTURE_MV134_AUDIT = (
    "  - partial (**step 1 merged**: independent D-034 review on `claude-opus-5-5` `ready-with-nits` `issuecomment-3`): fixture.\n"
    "  - **done** (fixture lane; D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-4`, fixture): "
    "**both labels are measured in both parts, without a repair.** The role hardly changes where both readings have one: `45` of "
    "`3,736` private sentences (`1.2 %`). What moves is which sentences have one label: `1,061` of `6,037` private role targets changed. "
    "Gemma says yes on `36 %` of the private sentences, Qwen on `26 %`; the `868` where they differ train as half yes, half no.\n"
)
# And so does the audit of MV-136, with the decision that followed it.
_FIXTURE_MV136_AUDIT = (
    "  - partial (**step 1 merged**: independent D-034 review on `claude-opus-5-5` `ready-with-nits` `issuecomment-5`): fixture.\n"
    "  - **done: the mark is not added** (fixture lane; D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-6`, fixture): "
    "three of D-162's four conditions fail. Kappa `0.4179` (bar `0.60`); `21` of `84` agreed yes without the limitation role, `0.25` "
    "(bar `0.35`); `0.0063` of all sentences (bar `0.01`); `10` documents (bar `10`, holds). Gemma says yes on `8.6 %`, Qwen on `2.7 %`. "
    "No person judged a sentence. **D-165** drops the mark for good; step 3 is not run.\n"
)
# The audits of MV-130, MV-137 and OOD-08 stand in their rows too; that of OOD-08 was ready on its second look.
_FIXTURE_MV130_AUDIT = (
    "  - partial (**step 1 merged**: second review `ready-with-nits` `issuecomment-7`): fixture.\n"
    "  - **done** (**step 2**: fixture lane; independent D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-8`, fixture): "
    "**the end is `no_shared_definition`.** On `363` public claims the two local readers agree on given or not given with kappa `0.2261` on "
    "the section and `0.3763` on the paragraph (bar `0.60`; lower ends `0.0839` and `0.2464`, bar `0.50`). This does not say that the claims "
    "lack grounds; no person judged one. No widening window is built, and MV-131 does not use grounds.\n"
)
_FIXTURE_MV137_AUDIT = (
    "  - partial (**step 1 merged**: independent D-034 review on `claude-opus-5-5` `ready-with-nits` `issuecomment-9`): fixture.\n"
    "  - **done** (**step 2**: fixture lane; independent D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-10`, fixture): "
    "**both arms keep the role on both tasks, so `128` is the candidate size for EX-01,** named with G-03.5. D128 minus C: macro-F1 "
    "`0.0101` (`-0.0161` to `0.0381`), P@5 `0.0024` (`-0.0028` to `0.0078`). \"Keeps\" rules out a loss of `0.03`, not every loss. "
    "LLM-built labels on `4,165` private sentences in `24` documents; no index is built or changed.\n"
)
_FIXTURE_OOD08_AUDIT = (
    "  - partial (**step 1 merged**: independent D-034 review on `claude-opus-5-5` `ready-with-nits` `issuecomment-11`): fixture.\n"
    "  - **done** (**step 2**: fixture lane; independent D-023 audit on `claude-opus-5-5` `issuecomment-12`, `0` blocking, `1` material and "
    "`1` minor wording, applied, second look `ready`; fixture): **\"no gain shown\" (end d).** Balanced accuracy on the `720` public pairs: "
    "`0.9635` for the fast score alone, `0.9615` with the model in the band, difference `-0.0021` (`-0.0146` to `0.0115`). Only `11` of the "
    "fast score's `28` errors lie in the band, so no gain could have shown. The candidate for G-04's slow step is the fast score alone at "
    "`5.5625`; fixture. LLM-built labels, no person judged a pair, not a G-04 pass.\n"
)
_FIXTURE_MV138_AUDIT = (
    "  - partial (**step 1 merged**: independent D-034 review on `claude-opus-5-5` `ready-with-nits` `issuecomment-13`): fixture.\n"
    "  - **done** (**step 2**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-14`, `0` blocking, `0` material, `0` minor; fixture): "
    "**the promise does not carry over** (`E = 0.1339`, 95% CI `0.1192` to `0.1493`, role temperature `1.7188`, `role_accept_tau = 0.7302`, `2,283` agreed sentences across `40` public documents, mean `1,056.1` shown; LLM-built, no person judged a label, not a G-04 pass). "
    "Driven by the `2` collapsed fold models (`0.6402` and `0.3772`) while the other `13` sit at `0.0703`–`0.0854`; counted by frozen rule with no post-hoc subset. "
    "Leads to: on text kinds the model was not trained on, a role is the candidate for being shown only after the slow layer confirms it, named to the operator with G-04. No flag, gate or default changes.\n"
)
_FIXTURE_MV135_AUDIT = (
    "  - partial (**step 2 merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-15`, `0` blocking, `0` material, `0` minor; fixture): "
    "**role reads `no clear difference`** (`-0.0000` `[-0.0170, +0.0149]` on (a) private, `+0.0020` `[-0.0123, +0.0162]` on (b) public), "
    "**seven kept marks read `uncertain`** (no upper end under `-0.02`, `4` of `14` lower ends under `-0.02`), "
    "**`states_own_conclusion` reads `usable`** (`0.8162` `[0.7774, 0.8411]` on (a), `0.8339` on (b)); **leads to `production_checkpoint`.** "
    "Notable finding: `2` of the `17` models collapsed on unseen text while passing training-text checks; both count by the frozen rules. LLM-built, no person judged a sentence, not a gate pass.\n"
    "  - **done** (**step 3, the production checkpoint, part 2 merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-16`, `0` blocking, `0` material, `0` minor; fixture): "
    "verdicts `isolated`, `trained_ok`, `calibration_improves`, `role_cutoff_set`, `serve_ready`, `production_bundle_ready`; "
    "seed `135101`, `9/9` heads `shown: true`, `role_accept_tau = 0.7302`, nested `error_accepted = 0.1032`, `$0.00` USD. "
    "**Limit:** single all-discovery checkpoint with no unseen-text check yet (given step 2's 2/17 fold-model collapse, checked on public text in `MV-141` / D-171 before rebuilding `MV-123`). LLM-built and provisional, no person judged a sentence, not a gate pass, unwired by design.\n"
)
_FIXTURE_MV141_AUDIT = (
    "  - partial (**step 1 merged**: independent D-034 blind-freeze review on `gemini-4-neon-medium` `ready` `issuecomment-17`, `0` blocking, `0` material, `0` nit): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-18`, `0` blocking, `0` material, `0` nit; fixture): "
    "verdict **`no_collapse_detected`** (`role_kappa = 0.7233` `[0.6974, 0.7482]`, `role_macro_f1 = 0.7438`, `states_own_conclusion` F1 `= 0.8817` `[0.8493, 0.9067]`, all `8` mark heads F1 `0.8077`–`0.9263`, `calibrated_error_accepted E = 0.0781` `[0.0619, 0.0952]` at frozen `tau = 0.7302`, `T = 1.7188`, `coverage_agreed = 0.5050`, `n_accepted_agreed = 1,153` / `2,283`; `$0.00` USD). "
    "**Leads to (D-171 verbatim):** checkpoint is cleared for rebuilding `MV-123` (`PR #1655`) step 1 freeze (still never running `test_half` without operator authorization). Strictly LLM-built and provisional, no person judged a sentence, not a gate pass, unwired by design, `test_half` untouched.\n"
)
_FIXTURE_MV131_AUDIT = (
    "  - partial (**Part 1 Step 1 merged — D-173**: independent D-034 blind-freeze review on `gemini-4-neon-medium` `ready` `issuecomment-19`, `0` blocking, `0` material, `0` nit): fixture.\n"
    "  - partial (**Part 1 Step 2 audited & merged — D-173**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-20`, `0` blocking, `0` material, `0` nit; fixture): "
    "**verdict `candidates_for_part2`.** All `4` `(reader, task)` pairs passed every validity bar on the first pass (`main = 525/525`, `repeat = 53/53`, `repeat_match >= 0.9929`, `check >= 0.9453`, `0` repairs; `$0.00` USD). "
    "**`9` of `16` frozen D-161 labels advance to Part 2** (`3` roles: `propose_or_recommend` `0.7100` vs `0.6970`, `compare_or_contrast` `0.7617` vs `0.7056`, `report_finding_or_observation` `0.6935` vs `0.6666`; "
    "`6` marks: `hedged` `0.8790` vs `0.7765`, `cites_source` `0.9643` vs `0.9017`, `evaluative` `0.8273` vs `0.5861`, `comparative_or_contrastive` `0.6906` vs `0.5860`, `causal_or_explanatory` `0.7130` vs `0.5922`, `states_own_conclusion` `0.6627` vs `0.6243`); "
    "`7` labels (`5` roles, `2` marks) do not advance. LLM-built and provisional, public OOD-01 only, no person judged a sentence or paragraph, not a gate pass, `test_half` untouched.\n"
    "  - partial (**Part 2 Step 1 merged — D-174**: independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready-with-nits` `issuecomment-21`, `0` blocking, `0` material, `2` minor): fixture.\n"
    "  - partial (**Part 2 Step 2 audited & merged — D-174**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-22`, `0` blocking, `0` material, `1` nit; fixture): "
    "**verdict `judge_not_admitted`.** Both local readers passed all `4` validity bars on first pass (`0` repairs) AND passed the Slice B forced-finds safety bar (`forced_finds_safe: true`: `gemma` `8/135 = 0.0593 [0.0278, 0.0977]`, `qwen` `4/135 = 0.0296 [0.0070, 0.0602]`). "
    "Held-back `claude-sonnet-5-5` passed synthetic accuracy (`14/16 = 0.8750`) but failed `repeat_below_0.85` (`19/30` answered twice, `16/30 = 0.5333` match; `$0.225506` USD across `76` calls; D-147 total `$23.165252 / $100.00`), so `read-judge` was not run (`0/207`). "
    "**Part 2b Step 1 launching next (`D-175`, CPU-only blind freeze):** one and only repaired `claude-sonnet-5-5` judge attempt (JSON-only `system` prompt + 3-read majority vote) reusing unmodified `D-174` local outputs (zero GPU re-runs). "
    "LLM-built and provisional, public OOD-01 only, no person judged a sentence or paragraph, not a gate pass, `test_half` untouched.\n"
    "  - partial (**Part 2b Step 1 merged — D-175**: independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready` `issuecomment-23`, `0` blocking, `0` material, `0` nit): fixture.\n"
    "  - **done** (**Part 2b Step 2 audited & merged — D-175 terminal stop**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready-with-nits` `issuecomment-24`, `0` blocking, `0` material, `1` minor nit; fixture): "
    "**verdict `judge_not_admitted` (closes `MV-131` per D-175 terminal one-attempt rule, no further judge retries).** "
    "Repaired held-back `claude-sonnet-5-5` (JSON-only `system` prompt + single-block JSON extraction + `attempts=2` + 3-read majority vote, `228/228` calls `ok` on attempt `1`, `$0.261008` USD, cumulative D-147 key total `$23.426260 / $100.00`) "
    "passed `trial_parsed` (`16/16 = 1.0`), `repeat_answered_twice` (`29/30 = 0.9667`), and `repeat_match` (`28/29 = 0.9655`; `28/30 = 0.9333` over total), "
    "but failed `synthetic_below_0.85` (`13/16 = 0.8125`). Per D-175, `read-judge` was skipped (`0/207` Slice A pairs judged; `run/judge-main.jsonl` absent). "
    "Unmodified `D-174` `local_valid: true` and `forced_finds_safe: true` (`gemma` `8/135 = 0.0593`, `qwen` `4/135 = 0.0296`) carry verbatim with zero GPU leases and zero local LLM calls. "
    "LLM-built and provisional, public OOD-01 only, no person judged a sentence or paragraph, not a gate pass, no flag/gate/default changed, `test_half` untouched.\n"
)
_FIXTURE_MV142_AUDIT = (
    "  - partial (**step 1 merged**: independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready-with-nits` `issuecomment-25`, `0` blocking, `0` material, `2` minor nits): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-26`, `0` blocking, `0` material, `0` nit, `215` rows / `1,302` checks / `0` mismatches; fixture): "
    "**`placement_verdict = placement_holds_and_transfers`** (Discovery CV student soft `home_pair_acc = 0.6273 [0.5916, 0.6582]`, `intruder_auc = 0.6036 [0.5610, 0.6401]`; Public OOD-01 `0.6102 [0.5760, 0.6406]`, `0.6367 [0.5862, 0.6875]`), "
    "**`student_structure_transfer = student_preserves_structure`** (transition `r = 0.9571` / `0.9407`, positional `r = 0.9894` / `0.9542`), "
    "**`structure_verdict = stickiness_or_position_only`** (teacher `Δ_nonself` positive on both splits `+0.0366 [+0.0014, +0.0685]` and `+0.0636 [+0.0294, +0.0996]` driven by within-paragraph transitions, while within-section `Δ_pos` crosses zero on both splits). "
    "Strictly LLM-built and provisional, no person judged a sentence, not a `G-05` pass, unwired by design, `test_half` untouched.\n"
)
_FIXTURE_MV143_AUDIT = (
    "  - partial (**step 1 audited and merged**: independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready` `issuecomment-27`, `0` blocking / `0` material / `0` nit): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-28`, `0` blocking / `0` material / `0` nit, `961` values + `4/4` digests + bitwise-exact clean-room recomputation, `0` mismatches; fixture): "
    "**`marks_over_roles_verdict = no_clear_mark_gain`** (Discovery CV `Δ_home_pair_acc = +0.0023 [-0.0214, +0.0213]`, `Δ_intruder_auc = +0.0050 [-0.0429, +0.0893]`; Public OOD-01 `+0.0115 [-0.0118, +0.0359]`, `-0.0022 [-0.0481, +0.0428]`), "
    "**`hybrid_over_bge_verdict = no_gain_over_bge`** (Discovery CV `Δ_home_pair_acc = +0.0055 [-0.0008, +0.0125]`, `Δ_intruder_auc = +0.0080 [-0.0111, +0.0281]`; Public OOD-01 `+0.0311 [+0.0166, +0.0450]`, `+0.0164 [-0.0186, +0.0510]`), "
    "**`bge_baseline_verdict = bge_holds_and_transfers`** (`bge_only` Discovery CV `0.7715 [0.7392, 0.8016]` / `0.7433 [0.6993, 0.7761]`; Public OOD-01 `0.5883 [0.5574, 0.6196]` / `0.6724 [0.6203, 0.7258]`; descriptive `bge_centered` reached `0.8288 [0.8018, 0.8518]` / `0.7580 [0.7150, 0.7887]` on Discovery CV and `0.7007 [0.6760, 0.7250]` / `0.7063 [0.6538, 0.7601]` on Public OOD-01). "
    "Strictly LLM-built and provisional, no person judged a sentence, not a `G-05` pass, unwired by design, `test_half` untouched.\n"
)
_FIXTURE_MV144_AUDIT = (
    "  - partial (**step 1 audited and merged**: independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready` `issuecomment-29`, `0` blocking / `0` material / `0` nit): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-30`, `0` blocking / `0` material / `0` nit, `1,329` leaf values bitwise-exact clean-room recomputation + `1,228` markdown/PR checks + `3/3` digests, `0` mismatches; fixture): "
    "**`centered_over_raw_verdict = centering_improves_placement`** (`bge_centered - bge_only`: Discovery CV `Δ_home_pair_acc = +0.0573 [+0.0449, +0.0699]`, `Δ_intruder_auc = +0.0109 [-0.0098, +0.0409]`; Public OOD-01 `+0.1124 [+0.0880, +0.1338]`, `+0.0468 [+0.0126, +0.0845]`), "
    "**`pca128_preservation_verdict = pca128_inconclusive`** (Discovery CV `-0.0161 [-0.0218, -0.0103]` / `-0.0249 [-0.0429, -0.0008]`; Public OOD-01 `-0.0115 [-0.0283, +0.0019]` / `-0.0092 [-0.0354, +0.0173]`; descriptive `pca256` `0.8247` / `0.6980`), "
    "**`hybrid_over_centered_verdict = partial_hybrid_gain`** (Discovery CV `Δ_intruder_auc = +0.0093 [+0.0015, +0.0251]`, `Δ_home_pair_acc = -0.0014 [-0.0048, +0.0017]`; Public OOD-01 `-0.0024 [-0.0077, +0.0026]` / `+0.0029 [-0.0156, +0.0210]`). "
    "Strictly LLM-built and provisional, no person judged a sentence, not a `G-05` pass, unwired by design, `test_half` untouched.\n"
)
_FIXTURE_MV145_AUDIT = (
    "  - partial (**step 1 audited and merged**: independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready-with-nits` `issuecomment-31`, `0` blocking / `0` material / `1` minor comment nit): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-32`, `0` blocking / `0` material / `0` nit, `1,430/1,430` leaves bitwise-exact clean-room recomputation + `772/772` exact values + `56/56` 4-dec pairs + `4/4` digests + `0` privacy hits; fixture): "
    "**`centered_margin_verdict = centering_improves_flagging`** (`bge_centered_margin - bge_only_margin`: Discovery CV `Δ_PR_AUC = +0.0821 [+0.0593, +0.1151]`, `Δ_funnel@20% = +0.0524 [+0.0213, +0.0976]`; Public OOD-01 `+0.1356 [+0.0982, +0.1819]`, `+0.2320 [+0.1720, +0.2862]`), "
    "**`fast_oof_over_centered_verdict = fast_oof_improves_flagging`** (`fast_oof_logistic - bge_centered_margin`: Discovery CV `Δ_PR_AUC = +0.0513 [+0.0005, +0.0931]`, `Δ_funnel@20% = +0.1204 [+0.0667, +0.1746]`; Public OOD-01 `+0.1001 [+0.0506, +0.1495]`, `+0.0442 [-0.0111, +0.1105]`), "
    "**`fast_operational_bar_verdict = fast_insufficient_for_funnel`** (`fast_oof_logistic`: Discovery CV `PR-AUC 0.2654`, `P@R50 0.2535`, `FF/doc@R50 11.0417`, `funnel@20% 0.6492` [CI lo `0.5869 < 0.70`]; Public OOD-01 `PR-AUC 0.3825`, `P@R50 0.3745`, `FF/doc@R50 3.6750`, `funnel@20% 0.5525` [CI lo `0.4581 < 0.70`]). "
    "Strictly LLM-built and provisional, no person judged a sentence, not a `G-05` pass, unwired by design, `test_half` untouched.\n"
)
_FIXTURE_MV146_AUDIT = (
    "  - partial (**step 1 audited and merged**: independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready-with-nits` `issuecomment-33`, `0` blocking / `0` material / `2` minor nits): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-34`, `0` blocking / `0` material / `0` nit, exact clean-room recomputation + `4/4` private digests + `0` privacy hits; fixture): "
    "**`reader_validity_verdict = neither_reader_valid`** (`qwen` passed `4/5` bars, `synthetic_accuracy = 11/16 = 0.6875 < 0.85`; `gemma` passed `4/5` bars, `synthetic_accuracy = 13/16 = 0.8125 < 0.85`), "
    "**`slow_operational_bar_verdict = not_measured`** (observed primary arms invalid under `D-180`: `qwen_slow` `TP=27 / FP=0`, `P_op=1.0000 [1.0000, 1.0000]`, `R_exact=0.1492 [0.0924, 0.2065]`, `FF_clean=0.0000`; `gemma_slow` `TP=29 / FP_clean=31 / FP_wrong=31`, `P_op=0.3187 [0.2165, 0.4444]`, `R_exact=0.1602 [0.1092, 0.2197]`, `FF_clean=0.7750`; `two_reader_consensus` `TP=16 / FP=0`, `P_op=1.0000`, `R_exact=0.0884 [0.0495, 0.1309]`, `FF_clean=0.0000`). "
    "Strictly LLM-built and provisional, Public OOD-01 only, no person judged a sentence, not a `G-05` pass, unwired by design, `test_half` & discovery untouched.\n"
)
_FIXTURE_MV147_AUDIT = (
    "  - partial (**step 1 audited and merged**: independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready-with-nits` `issuecomment-35`, `0` blocking / `0` material / `1` non-blocking nit): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-36`, `0` blocking / `0` material / `0` nit, exact clean-room recomputation + `4/4` private digests + `0` privacy hits; fixture): "
    "**`verifier_validity_verdict = both_verifiers_valid`** (`5/5` bars at `100%` for both `c0.qwen3.8-27b-hq` and `c2.gemma-26b`, resolving `MV-146`'s validity failure), "
    "**`two_layer_operational_bar_verdict = two_layer_insufficient_for_g05`** (`qwen_top2`: `TP=42`, `FP_clean=3`, `FP_wrong=7`, `P_op=0.8077 [0.7000, 0.9216]`, `FF_clean/doc=0.0750 [0.0000, 0.1750]`, `R_exact=0.2320 [0.1667, 0.2971]`; "
    "`qwen_top1`: `P_op=0.8718`, `FF_clean/doc=0.0500`, `R_exact=0.1878`; `gemma_top2`: `P_op=0.5063`, `FF_clean/doc=0.4750`, `R_exact=0.2210`; `consensus_top2`: `P_op=0.8857`, `FF_clean/doc=0.0500`, `R_exact=0.1713`; "
    "descriptive proposer ceiling `top1=73/181=0.4033`, `top2=99/181=0.5470`, conditional recall `qwen=43/99=0.4343`, `gemma=40/99=0.4040`). "
    "Strictly LLM-built and provisional, Public OOD-01 only, zero retraining, no person judged a sentence, not a `G-05` pass, unwired by design, `test_half` & discovery untouched.\n"
)
_FIXTURE_MV151_AUDIT = (
    "  - partial, Step 1 merged (independent D-034 blind-freeze audit `ready`, `0` blocking / `0` material / `0` nit, `issuecomment-43`): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0`, `301/301` JSON leaves bitwise-exact, `4/4` digests, `66/66` parity checks, `0` privacy hits, `issuecomment-44`; fixture): "
    "**`xenc_operational_verdict = xenc_insufficient_for_g05`**. "
    "Discovery 5-fold OOF (`104` perturbed + `104` clean sections, `1,804` sentences/arm): no threshold cleared `P_op >= 0.70` with `FF_clean/doc <= 1.0`, fallback `tau_oof = 1.0` (`oof_tp = 1, oof_fp_clean = 1, oof_r_exact = 0.0096, oof_p_op = 0.5000`); "
    "threshold-free OOF `PR-AUC = 0.1765 [0.1350, 0.3408]`, `ROC-AUC = 0.7497 [0.7200, 0.7923]`. "
    "Public OOD-01 (`40` docs, `181` perturbed + `181` clean sections, `5,868` sentences/arm): both `xenc_all_argmax_tau_oof` and `xenc_top4_argmax_tau_oof` flagged `0` sentences (`TP = 0, FP_clean = 0, R_exact = 0.0000, P_op = null`, "
    "paired `Δ_R_exact = -0.2762 [-0.3524, -0.2043]` vs `MV-149`, paired `Δ_PR_AUC = -0.0263 [-0.1069, 0.0535]` vs `MV-148` on the `1,657` Part B subset); "
    "descriptive full-section `PR-AUC = 0.1052 [0.0835, 0.1410]`, `ROC-AUC = 0.7504 [0.7153, 0.7830]`, `1,879.6 ms/doc` single-fold / `9,398.0 ms/doc` 5-fold (`11.47×`–`57.34×` faster than `MV-149`). "
    "Strictly self-supervised / LLM-built and provisional, no person judged a sentence, not a `G-05` pass, unwired by design, no flag/gate/default changed, `test_half` & `MV-33` untouched. Leads to `MV-152` (`D-186`).\n"
)
_FIXTURE_MV148_AUDIT = (
    "  - partial, Step 1 merged (independent D-034 blind-freeze audit `ready`, `0` blocking / `0` material / `0` nit, `issuecomment-37`): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-38`, `0` blocking / `0` material / `0` nit, `1,573/1,573` non-path JSON leaves bitwise-exact + `0` privacy hits; fixture): "
    "**`local_coherence_over_mv145_verdict = partial_local_coherence_gain`** (Discovery CV `Δ_pr_auc = +0.0767 [+0.0353, +0.1180]`, `0.2072 -> 0.2839`; Public OOD-01 `Δ_pr_auc = -0.0119 [-0.0583, +0.0340]`, `Δ_top2_recall_ceiling = +0.0110 [-0.0351, +0.0578]` `95/181 -> 97/181 = 53.59%`, no primary metric `ci_hi < 0.0`), "
    "**`proposer_operational_bar_verdict = proposer_still_insufficient`** (Discovery CV `P@R50 = 0.2103`, `FF/doc@R50 = 13.4583`; Public OOD-01 `P@R50 = 0.3463`, `FF/doc@R50 = 3.3500`, `top2_recall_ceiling = 0.5359 [0.4521, 0.6209]`; descriptive `top3_recall_ceiling = 125/181 = 0.6906 [0.6175, 0.7571]`, `top4_recall_ceiling = 147/181 = 0.8122 [0.7421, 0.8785]`). "
    "Strictly LLM-built and provisional, zero retraining, no person judged a sentence, not a `G-05` pass, unwired by design, `test_half` untouched.\n"
)
_FIXTURE_MV139_CLOSURE = (
    "  - **done** (fixture round; `verify-freeze ok=true` + frozen `report` + independent cross-check `0` diffs; seen: `docs/discovery/mv139-limitation-page-results-r313.md`): "
    "operator answered `28/30` with yes/no (`11` yes, `17` no, `2` not sure, `0` unanswered, `0` notes; general question on criticism of other people's work: `no`; `found_by_the_word_rule_for_criticism`: `3` yes, `3` no). "
    "One person, a chosen sample: Gemma `18/28` overall (`8/17` on `differ`, `4/5` on `both`, `6/6` on `neither`), Qwen `19/28` overall (`9/17` on `differ`, `4/5` on `both`, `6/6` on `neither`). Under D-168, closes `MV-140` without a run.\n"
)
_FIXTURE_MV140_CLOSURE = (
    "  - **done: closed without a run (D-168)** (fixture round; seen: `docs/discovery/mv139-limitation-page-results-r313.md`): "
    "although the operator answered `28/30 >= 20` sentences with yes or no and both readers cleared `>= 75%` on the agreed part (`10/11 = 0.9091`), "
    "neither cleared `>= 75%` on `differ` (Gemma `8/17 = 0.4706`, Qwen `9/17 = 0.5294` vs bar `>= 13/17`), with `0` operator notes; "
    "`state_limitation_or_caveat` stays the only place where the scheme holds limitations.\n"
)
_FIXTURE_MV149_AUDIT = (
    "  - partial, Step 1 merged (independent D-034 blind-freeze audit `ready`, `0` blocking / `0` material / `0` nit, `issuecomment-39`): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-40`, `0` blocking / `0` material / `0` nit, `1,679/1,679` non-path JSON leaves bitwise-exact + `952/952` markdown values + `4/4` digests + `0` privacy hits; fixture): "
    "**`verifier_validity_verdict = both_verifiers_valid`** (`5/5` bars for both `c0.qwen3.8-27b-hq` and `c2.gemma-26b`), "
    "**`two_layer_graded_operational_verdict = graded_two_layer_insufficient_for_g05`** (`qwen_top4_argmax_fixed_ge6`: `TP=50`, `FP_clean=3`, `FP_wrong=9`, `R_exact=0.2762 [0.2043, 0.3543]`, `P_op=0.8065 [0.6956, 0.9104]`, `FF_clean/doc=0.0750 [0.0000, 0.1500]`, `PR-AUC=0.6149`, `ROC-AUC=0.7891`, `Δ_R_exact vs MV-147=+0.0442 [-0.0166, 0.1029]`; "
    "`gemma_top4_argmax_fixed_ge6`: `R_exact=0.3591`, `P_op=0.3963`, `FF_clean/doc=1.2750`; `mean_top4_argmax_tau_oof`: `PR-AUC=0.6371`, `ROC-AUC=0.8099`, `P_op=0.7966`, `FF_clean/doc=0.1000`, `R_exact=0.2597`; "
    "descriptive `qwen` stayed bimodal `0`/`7-10` with `90` true intruders at `0` despite `top4` ceiling `147/181=81.22%`). "
    "Strictly LLM-built and provisional, Public OOD-01 only, zero retraining, no person judged a sentence, not a `G-05` pass, unwired by design, `test_half` & discovery untouched.\n"
)
_FIXTURE_MV151_AUDIT = (
    "  - partial, Step 1 merged (independent D-034 blind-freeze audit `ready`, `0` blocking / `0` material / `0` nit, `issuecomment-43`): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0`, `301/301` JSON leaves bitwise-exact, `4/4` digests, `66/66` parity checks, `0` privacy hits, `issuecomment-44`; fixture): "
    "**`xenc_operational_verdict = xenc_insufficient_for_g05`**. "
    "Discovery 5-fold OOF (`104` perturbed + `104` clean sections, `1,804` sentences/arm): no threshold cleared `P_op >= 0.70` with `FF_clean/doc <= 1.0`, fallback `tau_oof = 1.0` (`oof_tp = 1, oof_fp_clean = 1, oof_r_exact = 0.0096, oof_p_op = 0.5000`); "
    "threshold-free OOF `PR-AUC = 0.1765 [0.1350, 0.3408]`, `ROC-AUC = 0.7497 [0.7200, 0.7923]`. "
    "Public OOD-01 (`40` docs, `181` perturbed + `181` clean sections, `5,868` sentences/arm): both `xenc_all_argmax_tau_oof` and `xenc_top4_argmax_tau_oof` flagged `0` sentences (`TP = 0, FP_clean = 0, R_exact = 0.0000, P_op = null`, "
    "paired `Δ_R_exact = -0.2762 [-0.3524, -0.2043]` vs `MV-149`, paired `Δ_PR_AUC = -0.0263 [-0.1069, 0.0535]` vs `MV-148` on the `1,657` Part B subset); "
    "descriptive full-section `PR-AUC = 0.1052 [0.0835, 0.1410]`, `ROC-AUC = 0.7504 [0.7153, 0.7830]`, `1,879.6 ms/doc` single-fold / `9,398.0 ms/doc` 5-fold (`11.47×`–`57.34×` faster than `MV-149`). "
    "Strictly self-supervised / LLM-built and provisional, no person judged a sentence, not a `G-05` pass, unwired by design, no flag/gate/default changed, `test_half` & `MV-33` untouched. Leads to `MV-152` (`D-186`).\n"
)
_FIXTURE_MV150_AUDIT = (
    "  - partial, Step 1 merged (independent D-034 blind-freeze audit `ready`, `0` blocking / `0` material / `0` nit, `issuecomment-41`): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-42`, `0` blocking / `0` material / `0` nit, `449/449` non-path JSON leaves bitwise-exact + `4/4` digests + `0` privacy hits across `105` unique docs; fixture): "
    "**`verifier_validity_verdict = neither_verifier_valid`** (`qwen` `main_parse_rate = 347/362 = 0.9586`, `gemma` `328/362 = 0.9061`, both `< 0.98`, clearing the other `4/5` bars), "
    "**`listwise_two_layer_operational_verdict = not_measured`** (descriptively worse than `MV-149`: `qwen_listwise_top4` `TP=35`, `FP_clean=1`, `FP_wrong=5`, `R_exact=0.1934 [0.1402, 0.2515]`, `P_op=0.8537`, `FF_clean/doc=0.0250`, `Δ_R_exact vs MV-149=-0.0829 [-0.1374, -0.0312]`; "
    "`gemma_listwise_top4` `R_exact=0.2928`, `P_op=0.4862`, `FF_clean/doc=0.8250`; `consensus_listwise_top4` `R_exact=0.1602`, `P_op=0.9355`). "
    "Closes the zero-shot `26B–27B` local-LLM verifier line on Public OOD-01 per `D-184`. "
    "Strictly LLM-built and provisional, Public OOD-01 only, zero retraining, no person judged a sentence, not a `G-05` pass, unwired by design, `test_half` & discovery untouched.\n"
)
_FIXTURE_MV151_AUDIT = (
    "  - partial, Step 1 merged (independent D-034 blind-freeze audit `ready`, `0` blocking / `0` material / `0` nit, `issuecomment-43`): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0`, `301/301` JSON leaves bitwise-exact, `4/4` digests, `66/66` parity checks, `0` privacy hits, `issuecomment-44`; fixture): "
    "**`xenc_operational_verdict = xenc_insufficient_for_g05`**. "
    "Discovery 5-fold OOF (`104` perturbed + `104` clean sections, `1,804` sentences/arm): no threshold cleared `P_op >= 0.70` with `FF_clean/doc <= 1.0`, fallback `tau_oof = 1.0` (`oof_tp = 1, oof_fp_clean = 1, oof_r_exact = 0.0096, oof_p_op = 0.5000`); "
    "threshold-free OOF `PR-AUC = 0.1765 [0.1350, 0.3408]`, `ROC-AUC = 0.7497 [0.7200, 0.7923]`. "
    "Public OOD-01 (`40` docs, `181` perturbed + `181` clean sections, `5,868` sentences/arm): both `xenc_all_argmax_tau_oof` and `xenc_top4_argmax_tau_oof` flagged `0` sentences (`TP = 0, FP_clean = 0, R_exact = 0.0000, P_op = null`, "
    "paired `Δ_R_exact = -0.2762 [-0.3524, -0.2043]` vs `MV-149`, paired `Δ_PR_AUC = -0.0263 [-0.1069, 0.0535]` vs `MV-148` on the `1,657` Part B subset); "
    "descriptive full-section `PR-AUC = 0.1052 [0.0835, 0.1410]`, `ROC-AUC = 0.7504 [0.7153, 0.7830]`, `1,879.6 ms/doc` single-fold / `9,398.0 ms/doc` 5-fold (`11.47×`–`57.34×` faster than `MV-149`). "
    "Strictly self-supervised / LLM-built and provisional, no person judged a sentence, not a `G-05` pass, unwired by design, no flag/gate/default changed, `test_half` & `MV-33` untouched. Leads to `MV-152` (`D-186`).\n"
)
_FIXTURE_MV152_AUDIT = (
    "  - partial, Step 1 merged (independent D-034 blind-freeze audit `ready`, `0` blocking / `0` material / `0` nit, `issuecomment-45`): fixture.\n"
    "  - **done** (**step 2 audited and merged**: fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0`, `321/321` JSON leaves byte-identical, `125/125` markdown parity checks, `0` privacy hits across `102` unique docs, `signal_gates 0`, `issuecomment-46`; fixture): "
    "**`comp_xenc_operational_verdict = comp_xenc_insufficient_close_synthetic_placement`**. "
    "Discovery 5-fold OOF (`191` perturbed sections, `22` docs): standalone fallback `tau_oof = 2.96875` (`oof_r_exact = 0.1204`, `oof_p_op = 0.4107`, `PR-AUC = 0.3614`, `ROC-AUC = 0.7248`); "
    "3-feature hybrid `C = 0.1`, `tau_oof = 0.5568` (`oof_tp = 1`, `oof_r_exact = 0.0052`, `oof_p_op = 1.0000`, `PR-AUC = 0.4198`, `ROC-AUC = 0.7565`). "
    "Public OOD-01 zero-shot (`40` docs, `181` perturbed + `181` clean sections, `724` + `724` pinned top-4 candidates): "
    "standalone `TP = 5, FP_clean = 7, FP_wrong = 8, R_exact = 0.0276 [0.0058, 0.0517], P_op = 0.2500 [0.0769, 0.4768], FF_clean/doc = 0.1750, Δ_R_exact = -0.2486 [-0.3220, -0.1768]` vs `MV-149`, `Δ_PR_AUC = -0.0075` vs `MV-148`, top-4 `PR-AUC = 0.3482`, `ROC-AUC = 0.6975`; "
    "3-feature hybrid `0` flagged (`R_exact = 0.0000`, `P_op = null`, `Δ_R_exact = -0.2762` vs `MV-149`, `Δ_PR_AUC = +0.0339 [0.0007, 0.0745]` vs `MV-148`, top-4 `PR-AUC = 0.4069`, `ROC-AUC = 0.7582`); "
    "latency `467.985 ms/doc` single-fold / `2339.923 ms/doc` 5-fold (`46.06×` faster than `MV-149`). "
    "Strictly self-supervised / LLM-built and provisional, no person judged a sentence, not a `G-05` pass, unwired by design, no flag/gate/default changed, `test_half` & `MV-33` untouched. "
    "Per **D-186's binding terminal pivot rule**, synthetic single-sentence placement iteration closes and work pivots immediately to `MV-153` (`D-187`) + `G-05` Gate-Readiness Brief (`[A→H]`).\n"
)
_FIXTURE_MV153_AUDIT = (
    "  - **Step 1 (CPU, blind, review-gated, D-034 — merged `PR #1782`, independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready` `0/0/1` `issuecomment-47`):** fixture.\n"
    "  - **done (`PR #1784`, fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0` `issuecomment-48`, `8,711/8,711` JSON leaves bitwise identical + `264/264` markdown checks exact + `0` privacy/secret hits; `$0.00` USD):** "
    "**`missing_move_g05_operational_verdict = missing_move_insufficient_for_g05`** "
    "(Public OOD-01 zero-shot `all_student_eligible` `soft` at Discovery-OOF-frozen `tau_oof`: "
    "`d161_move_cooc` `P_op = 0.9000`, `R_op = 0.1366`, `FF_clean/doc = 0.4250`; "
    "`d161_move_plus_marks` `P_op = 0.8966`, `R_op = 0.1393`, `FF_clean/doc = 0.4500`; "
    "`hybrid_oof` `P_op = 0.8929`, `R_op = 0.1339`, `FF_clean/doc = 0.4500`) "
    "AND **`missing_move_beyond_topic_verdict = d161_moves_add_beyond_topic`** "
    "(size-bias-free Task B paired `Δ_presence_macro_auc` over `bge_topic`: "
    "`d161_move_plus_marks - bge_topic = +0.1240 [+0.0806, +0.1682]`, "
    "`hybrid_oof - bge_topic = +0.1147 [+0.0758, +0.1542]`). "
    "Strictly LLM-built and provisional, no person judged a sentence, not a `G-05` pass, no flag/gate/default changed, locked `test_half` (`29` docs) and `MV-33` (`7` docs) untouched. "
    "Feeds directly into the `G-05` Gate-Readiness Brief (`[A→H]`).\n"
)
_FIXTURE_MV154_AUDIT = (
    "  - **Step 1 (CPU, blind, review-gated, D-034 — merged `PR #1785`, independent D-034 blind-freeze audit on `gemini-4-neon-medium` `ready` `0/0/0`):** fixture.\n"
    "  - **done — closed terminally per D-189 (`PR #1787`, fixture lane; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0` `issuecomment-49`, `0` non-`freeze_sha256` diffs, `64/64` markdown checks exact, `0` privacy/secret hits; `$0.00` USD):** "
    "**`verdict = definition_below_agreement_bar` (`trigger_operator_page = false`)**. "
    "Validity `measured` (`0` repairs); `24`-item synthetic rule-check (`Arm V2`): `24/24` (`6/6` `external_work_polemic`) on both readers (`synthetic_ok: true`). "
    "Held-out agreement (`40` docs, `3,360` sents): `kappa(V1) = 0.3819 [0.2715, 0.4798]`, **`kappa(V2) = 0.5280 [0.4362, 0.6081]`** (fails `>= 0.60`), "
    "**`Δ_kappa = +0.1462 [+0.0713, +0.2216]`** (passes `>= +0.10` & `CI lo > 0`; `arxiv` `0.4295 -> 0.5335`, `Δ = +0.1040`; `gutenberg` `0.1940 -> 0.3761`, `Δ = +0.1821`). "
    "Base rate & ratio (`Arm V2`): `mean_yes_rate(V2) = 0.0521` (passes `[0.02, 0.15]`), `yes_rate_ratio(V2) = 2.3654` (fails `<= 2.0`; Gemma `246/3360` vs Qwen `104/3360`). "
    "D-162 role complementarity (`Arm V2` vs `mv134/table-public.jsonl`): `both_yes = 96`, `beside = 21`, `beside_share = 0.2188` (fails `>= 0.35`), `beside_of_all = 0.0063` (fails `>= 0.01`), `beside_docs = 15` (passes `>= 10`). "
    "Strictly LLM-built and provisional, no person judged a held-out sentence, unwired by design, no flag/gate/default changed, locked `test_half` (`29` docs) and `MV-33` (`7` docs) untouched. "
    "Per **D-189 item 3**, closed terminally without building the conditional operator review page.\n"
)
_FIXTURE_MV123_AUDIT = (
    "  - **done, Step 2 audited (R313/A712, PR #1790, fixture merge; independent D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0` `issuecomment-50`, `1,666/1,667` clean-room `evaluate` leaves bitwise-exact, `857/857` markdown parity checks exact, `0` privacy/secret hits; `$0.00` USD; seen: `docs/discovery/d119-mv123-test-half-one-shot-eval-results-r313.md`):** "
    "locked private `test_half` (`29` docs, `603` sections, `2,074` planned sentences, `97.35%` dual-reader coverage, `0` overlap, `i9_violations = 0`) primary verdicts (**`read_sentences_score_higher = false`**): "
    "**`reader_agreement_verdict = ood_teachers_reliable`** (`reader_role_kappa = 0.6082 [0.5615, 0.6534]`, `outside_rate = 0.0359`), "
    "**`role_verdict = strong_ood_generalization`** (`role_kappa = 0.7460 [0.7008, 0.7888]`, `error = 0.2107 <= 0.30`; frozen role cutoff `tau = 0.7302`, `T = 1.7188`: `coverage = 0.5408 [0.4970, 0.5869]`, `error_accepted = 0.0645 [0.0434, 0.0900]`), "
    "**`marks_verdict = all_7_passing_marks_generalize`** (all `7` kept `PASSING_MARKS` κ @ `0.50` in `0.7738`–`0.9212`; `states_own_conclusion` = `0.7953`, error `0.0988` @ `0.50` / `0.1005` @ bundle `0.450`); "
    "`read_minus_unread` model role κ `-0.0690 [-0.1321, +0.0000]`, reader role κ `+0.0066 [-0.0738, +0.0974]`. "
    "`unread_verdicts` (`n = 677`, no summary reads them): same three verdicts, `read_sentences_score_higher = false`. "
    "Strictly LLM-built and provisional (D-110, D-112, D-119, D-161, D-172, D-190); no expert or operator judged a label; not a gate pass; unwired by design; no flag, gate, or default changed. "
    "Next: `G-01`/`G-04` Gate-Readiness Brief (`[A→H]`) + `LP-18` dev-log refresh (`covers-through MV-123`).\n"
)
# Rows with their checkboxes: MV-37 is an old open row with a freeze record, below the rows the
# in-progress line looks at, and BM-05 is another; the others mirror a
# state with every result of the catalog merged, one frozen run (OOD-11) and four rows without a record.
_FIXTURE_ROWS = {
    "docs/todo-09-corpus.md": (
        "# Corpus rows (fixture)\n\n"
        "- [ ] **MV-37** `[A]` Old open row.\n"
        "- [x] **MV-118** `[A]` Row.\n"
        "- [x] **MV-119** `[A]` Row.\n"
        "- [x] **MV-120** `[A]` Row.\n"
        "- [x] **MV-121** `[A]` Row.\n"
        "- [x] **MV-122** `[A]` Row.\n"
        "- [x] **MV-123** `[A]` Row.\n" + _FIXTURE_MV123_AUDIT +
        "- [ ] **MV-124** `[A→H]` Row.\n"
        "- [x] **MV-125** `[A]` Row.\n"
        "- [x] **MV-126** `[A]` Row.\n"
        "- [x] **MV-127** `[A]` Row, open until the scheme is frozen.\n"
        "- [x] **MV-128** `[A]` Row.\n"
        "- [ ] **MV-129** `[A]` Row.\n"
        "- [x] **MV-132** `[A]` Row.\n"
        "- [x] **MV-133** `[A]` Row.\n"
        "- [x] **MV-134** `[A]` Row.\n" + _FIXTURE_MV134_AUDIT +
        "- [x] **MV-135** `[A]` Row.\n" + _FIXTURE_MV135_AUDIT +
        "- [x] **MV-136** `[A]` Row.\n" + _FIXTURE_MV136_AUDIT +
        "- [x] **MV-130** `[A]` Row.\n" + _FIXTURE_MV130_AUDIT +
        "- [x] **MV-137** `[A]` **Do `128` dimensions of BGE-M3 carry our own roles as well as all `1,024`?** Row.\n" + _FIXTURE_MV137_AUDIT +
        "- [x] **MV-138** `[A]` Row.\n" + _FIXTURE_MV138_AUDIT +
        "- [x] **MV-141** `[A]` Row.\n" + _FIXTURE_MV141_AUDIT +
        "- [x] **MV-131** `[A]` Row.\n" + _FIXTURE_MV131_AUDIT +
        "- [x] **MV-142** `[A]` Row.\n" + _FIXTURE_MV142_AUDIT +
        "- [x] **MV-143** `[A]` Row.\n" + _FIXTURE_MV143_AUDIT +
        "- [x] **MV-144** `[A]` Row.\n" + _FIXTURE_MV144_AUDIT +
        "- [x] **MV-145** `[A]` Row.\n" + _FIXTURE_MV145_AUDIT +
        "- [x] **MV-146** `[A]` Row.\n" + _FIXTURE_MV146_AUDIT +
        "- [x] **MV-147** `[A]` Row.\n" + _FIXTURE_MV147_AUDIT +
        "- [x] **MV-148** `[A]` Row.\n" + _FIXTURE_MV148_AUDIT +
        "- [x] **MV-139** `[A→H]` Row.\n" + _FIXTURE_MV139_CLOSURE +
        "- [x] **MV-140** `[A]` Row.\n" + _FIXTURE_MV140_CLOSURE +
        "- [x] **MV-149** `[A]` Row.\n" + _FIXTURE_MV149_AUDIT +
        "- [x] **MV-150** `[A]` Row.\n" + _FIXTURE_MV150_AUDIT +
        "- [x] **MV-151** `[A]` Row.\n" + _FIXTURE_MV151_AUDIT +
        "- [x] **MV-152** `[A]` Row.\n" + _FIXTURE_MV152_AUDIT +
        "- [x] **MV-153** `[A]` Row.\n" + _FIXTURE_MV153_AUDIT +
        "- [x] **MV-154** `[A→H]` Row.\n" + _FIXTURE_MV154_AUDIT
    ),
    "docs/todo-01-experiments.md": (
        "# Experiment rows (fixture)\n\n"
        "- [x] **OOD-02** `[A]` Row.\n"
        "- [x] **OOD-04** `[A]` Row.\n"
        "- [x] **OOD-05** `[A]` Row.\n"
        "- [x] **OOD-06** `[A]` Row.\n"
        "- [x] **OOD-07** `[A]` Row.\n" + _FIXTURE_OOD07_AUDIT +
        "- [x] **OOD-08** `[A]` Row.\n" + _FIXTURE_OOD08_AUDIT +
        "- [ ] **OOD-09** `[A]` Row.\n"
        "- [ ] **OOD-11** `[A]` Row.\n"
        "- [x] **LP-27** `[A]` Template pin.\n"
        "  - **done** (fixture, PR #1794, merge `96d3ff46`): updated `TEMPLATE_SHA`.\n"
        "- [x] **G-03.5** `[A]` Latency and memory.\n"
        "  - done (**D-193**, `PR #1803`, merge `a6e631f4`; runner R313/A719, PR #1797, merge `ea357347`; seen: `experiments/results/G-03.md`): live RTX 3090 `bf16` `BAAI/bge-m3` (`1,000` synthetic words / `63` sentences, `1024`-dim, `local_files_only=True`): warm median `0.1987 s/1k`, p95 `0.3270 s/1k`, first forward `1.7067 s/1k` (all `< 2.0 s`), cold load+embed `18.9955 s/1k` (`model_load_seconds = 17.2887 s`, accepted by **D-193** for persistent `EM-*` service), peak VRAM `2208.62 MB`, peak RSS `3357.43 MB`; `128`-dim PCA adopted for `EX-01`.\n"
        "- [x] **G-03.6** `[A→H]` Verdict.\n"
        "  - **done (`passed`, operator ruling D-193, `PR #1803`, merge `a6e631f4`, 2026-12-24; seen: `experiments/results/G-03.md`, `lint_result.py` exit `0`):** Gate `G-03` reads `passed`. Chosen default: `BAAI/bge-m3` independent sentence embeddings (`1024`-dim full, `128`-dim PCA for `EX-01` exemplar index); alternative encoders, contextual prefix, late chunking, ZCA whitening, and all-but-the-top dropped; cold-load caveat (`17.2887 s` one-time weight load) accepted for a persistent embedding service (`EM-*`). (Runner `experiments/gates/g03.py` + `experiments/preregistration/g03.json` merged in `R313/A719`, `PR #1797`, merge `ea357347`.)\n"
        "- [x] **G-04.5** `[H]` Precision audit of ~50 redundancy flags.\n"
        "  - partial (fixture, PR #1794, merge `96d3ff46`): `service/review_redundancy.py` build a deterministic `50`-flag redundancy precision review page. Stays partial (`[H]`): awaits loop-manager browser check and publication before the operator marks the 50 flags.\n"
        "  - **done (`D-194`, PR #1810, merge `037a4746`, 2026-12-25):** `G-04.5` satisfied as an operator touchpoint.\n"
        "- [x] **G-04.6** `[A→H]` Verdict.\n"
        "  - partial (fixture, PR #1793, merge `bead3ac8`): `experiments/preregistration/g04.json` and `experiments/gates/g04.py` (`verdict_hint=pending_g04_5_operator_audit`). Unwired by design in product code until `G-04` passes; `experiments/results/G-04.md` untouched (awaits `G-04.5` operator redundancy audit and `G-04.6` operator verdict).\n"
        "  - **done (`passed`, operator ruling D-194 / D-191 Option A, `R313/A730`, `PR #1811`, merge `a7fb0219`, 2026-12-25; seen: `experiments/results/G-04.md`, `lint_result.py` exit `0`):** Gate `G-04` reads `passed`.\n"
        "- [ ] **G-05.1** `[A]` Sequence fit runner.\n"
        "  - partial (fixture, PR #1799, merge `e6ed1d81`): added confirmed `experiments/preregistration/g05.json` and Stage-1 evidence aggregation & CLI to `experiments/gates/g05.py` (`verdict_hint = pending_g05_3_operator_review`). Stays partial & unwired in product code (`I6`, `0` gates passed); `experiments/results/G-05.md` untouched pending `G-05.3` operator review.\n"
        "- [ ] **G-05.3** `[H]` Review 20 flags.\n"
        "  - partial (fixture, PR #1800, merge `46b62b99`): `service/review_sequence_fit.py` build a deterministic `20`-flag sequence-fit review page. Stays partial (`[H]`): awaits loop-manager browser check and publication before the operator marks the 20 flags.\n"
        "  - compat fixed (fixture, PR #1801, merge `2a0b14eb`): `experiments/gates/g05.py::_extract_g05_3` now fail-closed ingests `service.review_sequence_fit read-answers` counts-only JSON.\n"
        "- [ ] **G-05.4** `[A→H]` Verdict.\n"
        "  - partial (fixture, PR #1799, merge `e6ed1d81`): `experiments/results/G-05.md` awaits `G-05.3` operator marks and operator verdict.\n"
    ),
    "docs/todo-02-embedding.md": (
        "# Embedding rows (fixture)\n\n"
        "- [x] **IR-04** `[A]` Latency benchmark, keystroke to updated fast-layer signal, p50 and p95 on a 100 000-word document.\n"
    ),
    "docs/todo-04-analysis.md": (
        "# Analysis rows (fixture)\n\n"
        "- [x] **LY-01** `[A]` Fast path.\n"
        "  - done for Stage-1 browser Workbench (fixture; live `D-209` RTX A2000 `6 GB` 3-model profile bench `gq` `4d06db6b6e` `gpu.a2000:6GB cpu:4` `OPENBLAS/OMP/MKL=4` peak allocated `4,771.54 MiB`, peak reserved `5,248.00 MiB`, `gq` `5.3/6 GB`, `within_vram_budget=true`, `all_invariants_clean=true`, `total_errors=0`, confirmed cache-hit p50 `31.45–32.24 ms`, **LLM-built / public-OOD provisional**, `expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict): fixture.\n"
        "  - partial (fixture, PR #1796, merge `7b17067c`): `analysis/bundle_fast_path.py` + live RTX 3090 `bf16` bench (`35.65 ms/sent` `b=1`, `6.52 ms/sent` `b=16`, `1540.03 MB` VRAM). Stays partial: unwired in the editor by design until `G-04` passes (`I6`).\n"
        "  - partial (fixture, PR #1813, merge `df1da29c`): `service/analysis_handler.py` (`TwoLayerAnalysisHandler`, `create_analysis_service`).\n"
        "  - partial (fixture, PR #1820, merge `b2b4a9d5`): wired opt-in loopback live analysis bridge in `editor/demo/`.\n"
        "  - partial (fixture, PR #1824, merge `056d3136`): `service/live_analysis_server.py` live RTX 3090 loopback benchmark (`docs/discovery/ly01-live-onnx-service-bench-r313.md`).\n"
        "  - partial (fixture, PR #1828, merge `9f3ee17f`): implemented **D-198** paired-segment side-by-side live overlay (`#paired-signals-panel`) and **D-197** strictly objective non-directive payload enrichment.\n"
        "  - partial (fixture, PR #1831, merge `2e21cf6c`): wired **D-192** Priority 1 (`make_contextual_density_detector`) and Priority 2 (`make_cross_section_consistency_detector`) into `service/live_analysis_server.py` behind strict default-OFF `bool` opt-in flags (`I6`).\n"
        "  - partial (fixture, PR #1833, merge `49b08aaa`): extended opt-in `editor/demo/` live analysis display for **D-192** P1 (`#descriptive-signals-panel`) and enriched P2 `cross_section_consistency` in `#paired-signals-panel`.\n"
        "  - partial (fixture, PR #1834, merge `3b109f91`): extended `service/live_analysis_server.py` (`run_benchmark` + `bench` CLI) for **D-192** P1/P2 (`docs/discovery/ly01-d192-live-bench-r313.md`).\n"
        "- [ ] **PT-05** `[A]` Export to ONNX.\n"
        "  - partial (fixture, PR #1796, merge `7b17067c`): `analysis/bundle_fast_path.py` `ModernBERT-large` serve bundle; live RTX 3090 `bf16` benchmark (synthetic only): `peak_vram_mb = 1540.03 MB`; `batch_size=1` median `35.6500 ms/sent`; `batch_size=16` median `6.5188 ms/sent`. Stays partial and remains unwired in the editor until `G-04` passes (`I6`).\n"
        "- [ ] **DS-03** `[A]` Scheduled retraining.\n"
        "  - partial (fixture, PR #1795, merge `c89a4a65`): `analysis/distill_scheduler.py` chains multi-model LLM consensus (`D-170`). Stays partial: unwired in a live corpus distillation cron/editor loop until real corpus embeddings & `G-04` pass.\n"
        "- [ ] **DS-04** `[A]` Drift report.\n"
        "  - partial (fixture, PR #1795 merge `c89a4a65`): emitted atomically in `analysis/distill_scheduler.py`. Stays partial and unwired until `G-04` pass.\n"
        "- [x] **LY-08** `[A]` Live debug panel & DisagreementMonitor.\n"
        "- [x] **RD-03** `[A]` Per-document suppression.\n"
        "- [x] **LY-04** `[A]` Reconciliation.\n"
        "- [x] **LY-05** `[A]` Staleness.\n"
        "- [x] **LY-06** `[A]` Slow-layer cache.\n"
        "- [x] **LY-07** `[A]` Visibility policy.\n"
        "- [x] **LY-09** `[A]` Slow path forgets deleted sections.\n"
        "- [x] **LY-10** `[A]` Shared reconciler store safety.\n"
        "- [x] **LY-11** `[A]` Sentence-keyed slow result.\n"
    ),
    "docs/todo-05-visualization.md": (
        "# Visualization rows (fixture)\n\n"
        "- [x] **OV-01** `[A]` Row.\n"
        "- [x] **OV-02** `[A]` Row.\n"
        "- [x] **OV-04** `[A]` Row.\n"
        "- [x] **IN-01** `[A]` Row.\n"
        "- [x] **IN-02** `[A]` Row.\n"
        "- [x] **IN-03** `[A]` Row.\n"
        "- [x] **IN-04** `[A]` Row.\n"
        "- [x] **IN-05** `[A]` Row.\n"
        "- [x] **LG-03** `[A]` Row.\n"
        "- [x] **LG-04** `[A]` Row.\n"
        "- [x] **LG-05** `[A]` Row.\n"
        "- [x] **RE-03** `[A]` Row.\n"
    ),
    "docs/todo-06-editor.md": (
        "# Editor rows (fixture)\n\n"
        "- [x] **ED-04** `[A]` Row.\n"
        "- [x] **ED-05** `[A]` Row.\n"
        "- [x] **AP-02** `[A]` Row.\n"
        "- [x] **AP-03** `[A]` Row.\n"
        "- [x] **AP-04** `[A]` Row.\n"
        "- [x] **AP-05** `[A]` Row.\n"
        "- [x] **IA-05** `[A]` Row.\n"
        "- [x] **BH-05** `[A]` Row.\n"
    ),
    "docs/todo-07-proposals.md": (
        "# Proposals rows (fixture)\n\n"
        "- [ ] **GE-03** `[A]` Several candidates per request.\n"
        "  - partial (fixture, PR #2002): `service/proposal_bridge.py` verified live in `experiments/results/GE-03-live-proposal-browser.json` behind default-OFF `I6`.\n"
        "- [ ] **GE-04** `[A]` Local LLM through OpenAI-compatible endpoint.\n"
        "  - partial (fixture, PR #2002): local-only `LLMClient` wired through `service/proposal_bridge.py` behind default-OFF `I6`.\n"
        "- [ ] **VF-08** `[A]` Filter.\n"
        "  - partial (fixture, `PR #2003`): `.proposal-hidden-counter` and reveal toggle wired in `editor/src/proposal.js` behind default-OFF `I6`.\n"
        "- [ ] **VF-09** `[A]` Critic rerank.\n"
        "  - partial (fixture, `PR #2003`): `.proposal-candidates-bar` switcher and non-directive ordering note wired in `editor/src/proposal.js` behind default-OFF `I6`.\n"
        "- [x] **UX-05** `[A]` Row.\n"
    ),
    "docs/todo-08-evaluation.md": (
        "# Evaluation rows (fixture)\n\n"
        "- [x] **BM-02** `[A]` Row.\n"
        "- [ ] **BM-05** `[A]` Old open row.\n"
        "- [x] **BM-06** `[A]` Row.\n"
        "- [x] **BM-07** `[A]` Row.\n"
        "- [x] **BM-08** `[A]` Row.\n"
        "- [x] **BM-09** `[A]` Row.\n"
        "- [x] **CE-03** `[A]` Gate statuses visible in the app's debug panel.\n"
        "- [ ] **BM-10** `[A]` Row.\n"
    ),
}
_FIXTURE_FREEZES = {
    "fixture-mv37-freeze-r313.md": "# MV-37 · Fixture run: Step 1 freeze\n\nNo figure here.\n",
    "fixture-mv120-freeze-r313.md": "# MV-120 · Fixture run: Step 1 D-034 Freeze\n\nNo figure here.\n",
    "fixture-mv122-freeze-r313.md": "# MV-122 · Fixture run: Step 1 freeze\n\nNo figure here.\n",
    "fixture-ood04-freeze-r313.md": "# OOD-04 · Fixture run: Step 1 D-034 Freeze\n\nNo figure here.\n",
    "fixture-ood11-freeze-r313.md": "# OOD-11 Step 1: Fixture blind freeze of a public set\n\nNo figure here.\n",
}


# The record of MV-124 in the form PR #1644 carries it: its file name, its heading and three of
# its section headings. It is the record of a built page and has no Step 2; no text of the page
# or of its pool is here.
_MV124_RECORD_NAME = "mv124-scheme-page-public-r313.md"
_MV124_RECORD = (
    "# MV-124 · The scheme MV-122 trains, shown on public text: freeze, private preview and browser look\n\n"
    "Fixture: heading and form only.\n\n"
    "## 1. Premises, checked at the base before any code\n\n"
    "## 4. The freeze of the first build (superseded, never shown; made once, before its build, and not changed)\n\n"
    "## 9. Repair 1: the code, the counts by rule and the second freeze\n"
)


def _live_root_uses(source: str) -> dict[str, int]:
    """Functions of `source` that name the live checkout, with how often (static half of the guard).

    Counted: the name `REPO_ROOT`, the builder's `DEFAULT_REPO_ROOT` (as a name, an attribute or
    an import under another name), `__file__` (a path built from it resolves into the checkout),
    a string that holds one of these names, and a call of the builder's `build_dev_log` without
    `repo_root` or of its `main` without `--repo`, which both fall back to the live checkout.
    """
    users: dict[str, int] = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        uses = 0
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id in ("REPO_ROOT", "DEFAULT_REPO_ROOT", "__file__"):
                uses += 1
            elif isinstance(sub, ast.Attribute) and sub.attr in ("REPO_ROOT", "DEFAULT_REPO_ROOT"):
                uses += 1
            elif isinstance(sub, ast.alias) and sub.name in ("REPO_ROOT", "DEFAULT_REPO_ROOT"):
                uses += 1
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "REPO_ROOT" in sub.value:
                uses += 1
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if sub.func.attr == "build_dev_log" and sub.args == [] and "repo_root" not in {k.arg for k in sub.keywords}:
                    uses += 1
                elif sub.func.attr == "main" and "--repo" not in ast.unparse(sub):
                    uses += int(isinstance(sub.func.value, ast.Name) and sub.func.value.id == "build_dev_log")
        if uses:
            users[node.name] = uses
    return users


def _docs_readers() -> list[str]:
    """Every function of the builder with a `pathlib.Path` parameter, but for `_NOT_DOCS_READERS`."""
    from scripts import build_dev_log

    names = []
    for name, fn in vars(build_dev_log).items():
        if not inspect.isfunction(fn) or fn.__module__ != build_dev_log.__name__ or name in _NOT_DOCS_READERS:
            continue
        if any("pathlib.Path" in str(p.annotation) for p in inspect.signature(fn).parameters.values()):
            names.append(name)
    return sorted(names)


def _real(path: object, base: str = "") -> str:
    """`path` with symlinks resolved, relative to `base`; "" for what is not a path (a file descriptor)."""
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not isinstance(path, str) or not path or "\0" in path:
        return ""
    try:
        return os.path.realpath(os.path.join(base, path) if base else path)
    except (OSError, ValueError):
        return ""


def _below(real: str, top: str) -> bool:
    return bool(real) and (real == top or real.startswith(top + os.sep))


def _in_live_docs(real: str) -> str:
    """A resolved path as `docs/...` or `experiments/results/...` of the live checkout, or ""."""
    live = str(_WATCH["live"])
    if any(_below(real, os.path.join(live, top)) for top in _LIVE_DOC_DIRS):
        return os.path.relpath(real, live)
    return ""


_SHELLS = frozenset({"sh", "bash", "dash", "ksh", "zsh"})


def _command_reads_live(command: object, cwd: object = None) -> str:
    """What a command string reads of the live checkout: a shell line, or the program of `python -c`.

    The string is cut into words at blanks, quotes, brackets and shell signs, and the words are read
    as a command line; from each word `git` on they are read as a git call as well. After a change
    of directory (`cd`, `os.chdir`) the words that follow are read once more from there; options
    before the directory (`cd -- DIR`, `cd -P DIR`) are skipped.
    """
    text = os.fsdecode(command) if isinstance(command, (str, bytes)) else ""
    words = [w for w in re.split(r"[\s'\"`()\[\]{}<>|;&$,:=]+", text) if w]
    places: list[tuple[list[str], object]] = [(words, cwd)]
    here = _real(cwd) or os.getcwd()
    for i, word in enumerate(words[:-1]):
        if word in ("cd", "pushd") or word.endswith("chdir"):
            at = next((j for j in range(i + 1, len(words)) if not words[j].startswith("-")), 0)
            if at:
                here = _real(words[at], here)
                places.append((words[at + 1 :], here))
    for rest, place in places:
        for call in (["sh", *rest], *(rest[i:] for i, w in enumerate(rest) if os.path.basename(w) == "git")):
            found = _child_reads_live(call, place)
            if found:
                return found
    return ""


def _command_strings(args: list[str]) -> list[str]:
    """The program a command line carries in an argument: after `-c`, also as `bash -cx` or `python -cCODE`.

    What is returned is taken out of `args`, so that it is read by its words only.
    """
    name = os.path.basename(args[0])
    for i, arg in enumerate(args[1:], 1):
        if name.startswith("python") and (m := re.fullmatch(r"-[a-zA-Z]*?c(.+)", arg, flags=re.DOTALL)):
            del args[i]
            return [m.group(1)]
        if re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*" if name in _SHELLS else r"-[a-zA-Z]*c", arg):
            at = next((j for j in range(i + 1, len(args)) if not args[j].startswith(("-", "+"))), 0)
            return [args.pop(at)] if at else []
    return []


def _child_reads_live(argv: object, cwd: object = None) -> str:
    """What the command line of a child process reads of the live checkout, or "" when nothing.

    A child runs outside the recorder, so its command line is read instead:
    1. the builder without `--repo`, or with a `--repo` inside the live checkout, builds from the
       live docs (without the option it falls back to the checkout its script is in);
    2. git on the live checkout (`-C`, the working directory or an argument), with a subcommand
       that hands out file content or history;
    3. any argument that is the live checkout itself or a path below its docs, alone or as the
       value of `--option=value` or of a `file://` address;
    4. the string after `-c` (`bash -c`, `bash -cx`, `python -c`, `python -cCODE`), read by its
       words (`_command_reads_live`). The string of `os.system` is read the same way.

    Not seen, because only running the child would show it: a path the child puts together itself
    (a variable, a wildcard, joined strings), what a script file it starts reads, a script it is
    given on its standard input (the audit event does not carry the input), and a process
    started without `subprocess` or `os.system` (`os.posix_spawn`, `os.exec*`). In this process
    a read through a directory descriptor (`dir_fd`) and a check that a file exists are not seen.
    A word that only looks like a live path is reported: the guard errs towards a red test.
    """
    live = str(_WATCH["live"])
    args = [os.fsdecode(a) for a in (argv if isinstance(argv, (list, tuple)) else [argv]) if isinstance(a, (str, bytes, os.PathLike))]
    if not args:
        return ""
    if os.path.basename(args[0]) != "git":
        for program in _command_strings(args):  # read by its words, once; the rest is read below
            found = _command_reads_live(program, cwd)
            if found:
                return found
    base = _real(cwd) or os.getcwd()
    if any("build_dev_log" in a for a in args):
        repos = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--repo"]
        repos += [a.split("=", 1)[1] for a in args if a.startswith("--repo=")]
        if not repos or any(_below(_real(repo, base), live) for repo in repos):
            return "child: the builder on the live checkout"
    values = [v for a in args[1:] for v in {a, a.split("=", 1)[-1], a.removeprefix("file://")}]
    if os.path.basename(args[0]) == "git":
        git_dir, sub, i = base, "", 1
        while i < len(args):
            if args[i] in ("-C", "-c", "--git-dir", "--work-tree", "--namespace"):
                if args[i] == "-C" and i + 1 < len(args):
                    git_dir = _real(args[i + 1], git_dir)
                i += 2
            elif args[i].startswith("-"):
                i += 1
            else:
                sub = args[i]
                break
        if sub in _GIT_NO_CONTENT:
            return ""
        # A bare word is a subcommand, a revision or a path inside `git_dir`; only an absolute
        # value can name another checkout. `clone` and `init` read the repository their
        # arguments name, not the one they are started in.
        here = _below(git_dir, live) and sub not in _GIT_READS_ITS_ARGUMENT
        if here or any(os.path.isabs(v) and _below(_real(v), live) for v in values):
            return f"child: git {sub} on the live checkout"
        return ""
    for value in values:
        real = _real(value, base)
        if real == live or _in_live_docs(real):
            return f"child: {os.path.relpath(real, live)}"
    return ""


def _audit(event: str, args: tuple) -> None:
    """Audit hook: while a test runs, record what this process opens, lists or starts on the live docs."""
    if not _WATCH["on"]:
        return
    if event == "open" or event in ("os.scandir", "os.listdir"):
        real = _real(args[0]) if args else ""
        rel = _in_live_docs(real)
        # An opened directory is not a read, and `shutil.rmtree` opens each folder of a temporary
        # tree by its bare name beside a directory descriptor (the event does not carry the
        # descriptor): a folder `docs` would look like the live one. A listing is its own event.
        if rel and not (event == "open" and os.path.isdir(real)):
            _LIVE_READS.append(f"{'open' if event == 'open' else 'list'} {rel}")
    elif event == "subprocess.Popen":
        found = _child_reads_live(args[1], args[2]) if len(args) > 2 else ""
        if found:
            _LIVE_READS.append(found)
    elif event == "os.system" and args:
        found = _command_reads_live(args[0])
        if found:
            _LIVE_READS.append(found)


def _watch_live_root() -> None:
    """Run-time half of the guard: the recorder of the docs readers and the audit hook."""
    from scripts import build_dev_log

    live = REPO_ROOT.resolve()
    _WATCH["live"] = os.path.realpath(live)

    def watched(name: str, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for value in (*args, *kwargs.values()):
                if isinstance(value, pathlib.Path):  # every path the builder takes is a `pathlib.Path`
                    resolved = value.resolve()
                    if _WATCH["on"] and (resolved == live or live in resolved.parents):
                        _LIVE_READS.append(name)
            return fn(*args, **kwargs)

        return wrapper

    for name in _docs_readers():
        _UNWATCHED[name] = getattr(build_dev_log, name)
        setattr(build_dev_log, name, watched(name, _UNWATCHED[name]))
    if not _WATCH["hooked"]:
        sys.addaudithook(_audit)
        _WATCH["hooked"] = True


def _records_of(entry: dict[str, str]) -> list[str]:
    """The records a row of the catalog rests on: its own and any secondary tracked records."""
    rels = [entry[key] for key in ("path", "beside") if key in entry and entry[key] != "docs/decisions.md"]
    if "also" in entry:
        rels.extend(rel for rel in entry["also"].split() if rel != "docs/decisions.md")
    return rels


_FIXTURE_D209_SUMMARY: dict[str, object] = {
    "all_invariants_clean": True,
    "all_vram_under_5500_mb": True,
    "basis": "llm_built_public_ood_provisional",
    "cost_usd": 0.0,
    "cuda_device_name": "NVIDIA RTX A2000 12GB",
    "device": "cuda",
    "doc_count": 5,
    "expert_count": 0,
    "gpu_claim": "gpu.a2000:6GB",
    "max_peak_allocated_vram_mb": 4771.54,
    "max_peak_reserved_vram_mb": 5248.0,
    "max_peak_vram_mb": 4771.54,
    "offline": True,
    "profiles": {
        "baseline": {
            "all_invariants_clean": True,
            "async_nli_totals": {"errors": 0},
            "confirmed_cache_hit_median_ms": 32.2366,
            "within_vram_budget": True,
        },
        "widened_claim_roles": {
            "all_invariants_clean": True,
            "async_nli_totals": {"errors": 0},
            "confirmed_cache_hit_median_ms": 31.452,
            "within_vram_budget": True,
        },
    },
    "schema": "ly01-d192-modernbert-profile-bench/1",
    "total_errors": 0,
    "vram_budget_mb": 5500.0,
    "vram_limit_mb": 5500.0,
    "within_vram_budget": True,
}


_FIXTURE_UX01_03_BROWSER: dict[str, object] = {
    "check": "UX-01-03-proposal-browser",
    "assignment": "R313/A911",
    "provenance": {
        "basis": "LLM-built / synthetic browser verification (provisional)",
        "expert_count": 0,
        "cost_usd": 0,
        "offline_i9": True,
        "note": "Provisional synthetic Headless Chromium E2E verification; not a G-02/G-08 gate verdict.",
    },
    "all_passed": True,
    "cases_total": 4,
    "cases_passed": 4,
    "cases": [
        {
            "viewport": vp,
            "theme": th,
            "passed": True,
            "default_off_zero_requests": True,
            "del_count": 1,
            "ins_count": 1,
            "verification_axes_count": 6,
            "verification_axes_ok": ["Support preserved", "Length delta"],
            "verification_axes_not_available_count": 4,
            "vf11_methods_visible": True,
            "verification_panel_non_zero_bbox": True,
            "zero_doc_steps_on_open": True,
            "zero_doc_steps_on_escape_reject": True,
            "accept_mutated_doc": True,
            "accept_provenance_machine": True,
            "accept_log_count_exact": True,
            "reject_panel_values_ok": True,
            "accept_panel_values_ok": True,
            "undo_restored_exact_hash": True,
            "manual_edit_logged_el02": True,
            "edit_log_entries_count": 5,
            "acceptance_stats_refreshed": True,
            "inline_style_nodes_count": 0,
            "banned_i8_strings_count": 0,
            "undefined_strings_count": 0,
            "horizontal_overflow_px": 0,
            "console_or_page_errors_count": 0,
            "external_requests_count": 0,
        }
        for vp in ("1440x900", "390x844")
        for th in ("light", "dark")
    ],
}

_FIXTURE_GE03_LIVE_BROWSER: dict[str, object] = {
    "check": "GE-03-live-proposal-browser",
    "assignment": "R313/A912",
    "model": "gemma-26b-gguf",
    "llm_gateway_url": "http://127.0.0.1:9292/v1",
    "allow_lan": False,
    "gq_lease_id": "fixture000",
    "unload_result": "unloaded: fixture",
    "provenance": {
        "basis": "LLM-built / synthetic live-LLM browser verification (provisional)",
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline_local_only": True,
        "g02_gate_verdict": False,
        "note": "Provisional live local-LLM Headless Chromium E2E verification on synthetic text only; not a G-02/G-08 gate verdict.",
    },
    "all_passed": True,
    "cases_total": 2,
    "cases_passed": 2,
    "cases": [
        {
            "viewport": "1440x900",
            "theme": th,
            "passed": True,
            "status_mode_local_llm": True,
            "llm_latency_ms": 5000,
            "generation_run_id": "a" * 64,
            "del_count": 4,
            "ins_count": 5,
            "verification_axes_count": 6,
            "verification_axes_ok": ["Support preserved", "Length delta"],
            "verification_axes_not_available_count": 4,
            "vf11_methods_visible": True,
            "zero_doc_steps_on_open": True,
            "accept_mutated_doc": True,
            "accept_provenance_machine": True,
            "accept_log_count_exact": True,
            "accept_run_id_hex64": True,
            "accept_panel_values_ok": True,
            "undo_restored_exact_hash": True,
            "manual_edit_logged_el02": True,
            "inline_style_nodes_count": 0,
            "banned_i8_strings_count": 0,
            "undefined_strings_count": 0,
            "horizontal_overflow_px": 0,
            "console_or_page_errors_count": 0,
            "external_requests_count": 0,
        }
        for th in ("light", "dark")
    ],
}


def _write_fixture_repo(dst: pathlib.Path) -> pathlib.Path:
    """Write the pinned docs state into `dst` (a checkout without `.git`)."""
    from scripts import build_dev_log

    (dst / "docs" / "discovery").mkdir(parents=True)
    (dst / "experiments" / "results").mkdir(parents=True)
    (dst / "output" / "ly01-modernbert-nli-bench-r313").mkdir(parents=True)
    (dst / "docs" / "todo.md").write_text(_FIXTURE_TODO, encoding="utf-8")
    (dst / "docs" / "decisions.md").write_text(_FIXTURE_DECISIONS, encoding="utf-8")
    (dst / "output" / "ly01-modernbert-nli-bench-r313" / "d209_a2000_profile_summary.json").write_text(
        json.dumps(_FIXTURE_D209_SUMMARY, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for rel, text in _FIXTURE_ROWS.items():
        (dst / rel).write_text(text, encoding="utf-8")
    for name, text in _FIXTURE_FREEZES.items():
        (dst / "docs" / "discovery" / name).write_text(text, encoding="utf-8")
    for entry in build_dev_log._READING_CATALOG:
        for rel in _records_of(entry):
            if not (dst / rel).exists():
                shutil.copyfile(REPO_ROOT / rel, dst / rel)
    return dst


def setUpModule() -> None:
    global DOCS, _FIXTURE_TMP
    _FIXTURE_TMP = tempfile.TemporaryDirectory(prefix="dev-log-fixture-")
    DOCS = _write_fixture_repo(pathlib.Path(_FIXTURE_TMP.name) / "repo")
    _watch_live_root()


def tearDownModule() -> None:
    from scripts import build_dev_log

    _WATCH["on"] = False
    for name, fn in _UNWATCHED.items():
        setattr(build_dev_log, name, fn)
    _UNWATCHED.clear()
    if _FIXTURE_TMP is not None:
        _FIXTURE_TMP.cleanup()


def _copy_fixture(dst: pathlib.Path) -> pathlib.Path:
    """A private, mutable copy of the pinned docs state."""
    shutil.copytree(DOCS, dst)
    return dst


def _page_counts(html_text: str) -> dict[str, int]:
    """Bytes, rendered words and visible prose words of the main view (the D-113 addendum caps)."""
    body_m = re.search(r"<body\b[^>]*>(.*)</body>", html_text, flags=re.DOTALL)
    main_m = re.search(r'<main class="paper doc">(.*?)</main>', html_text, flags=re.DOTALL)
    assert body_m is not None and main_m is not None
    main_visible = re.sub(r"<details\b[^>]*>.*?</details>", " ", main_m.group(1), flags=re.DOTALL)
    return {
        "bytes": len(html_text.encode("utf-8")),
        "words": len(_rendered_words(body_m.group(1))),
        "prose": len(_rendered_words(main_visible, include_svg=False)),
    }


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_template_dir(tmp_dir: pathlib.Path) -> pathlib.Path:
    if (TEMPLATE_DIR / "report.css").is_file() and (TEMPLATE_DIR / "report.js").is_file():
        return TEMPLATE_DIR
    stub = tmp_dir / "template-stub"
    stub.mkdir(parents=True, exist_ok=True)
    (stub / "report.css").write_text("/* stub report.css */\n", encoding="utf-8")
    (stub / "report.js").write_text("/* stub report.js */\n", encoding="utf-8")
    return stub


def _rendered_words(html_fragment: str, *, include_svg: bool = True) -> list[str]:
    """Approximate browser-rendered text words for an HTML fragment."""
    cleaned = re.sub(r"<script\b[^>]*>.*?</script>", " ", html_fragment, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<style\b[^>]*>.*?</style>", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if not include_svg:
        cleaned = re.sub(r"<svg\b[^>]*>.*?</svg>", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.findall(r"\S+", cleaned)


class TestBuildDevLog(unittest.TestCase):
    """Unit and end-to-end tests for the static development log builder."""

    def setUp(self) -> None:
        _LIVE_READS.clear()
        _WATCH["on"] = True

    def tearDown(self) -> None:
        # D-123 item 6: only the tests named in `_LIVE_ROOT_TESTS` read the live checkout.
        _WATCH["on"] = False
        if self._testMethodName not in _LIVE_ROOT_TESTS:
            self.assertEqual(
                _LIVE_READS, [], f"{self._testMethodName} read the live checkout through {sorted(set(_LIVE_READS))}"
            )

    def test_imports_and_public_api(self) -> None:
        from scripts import build_dev_log

        self.assertTrue(callable(build_dev_log.build_dev_log))
        self.assertTrue(callable(build_dev_log.check_privacy))
        self.assertTrue(callable(build_dev_log.sanitize_text))
        self.assertTrue(callable(build_dev_log.validate_output_dir))
        self.assertTrue(callable(build_dev_log.parse_backlog_history))

    def test_privacy_guard_refuses_private_paths_secrets_and_emails(self) -> None:
        from scripts import build_dev_log

        safe_html = (
            "<p>See <code>docs/todo.md</code>, <code>experiments/results/G-01.md</code>, "
            "and <code>service/review_server.py</code>. Artifact stored at [private artifact].</p>"
        )
        build_dev_log.check_privacy(safe_html)

        forbidden_samples = [
            "<p>Read output/moves/mv42-r313/results.json</p>",
            "<p>Page at output/review-server/moves-r313</p>",
            "<p>Loaded credentials from .env file</p>",
            "<p>Token sk-1234567890abcdef</p>",
            "<p>Token ghp_1234567890abcdef123456</p>",
            "<p>Header: Bearer eyJhbGciOiJIUzI1NiJ9.payload</p>",
            "<p>DEEPSEEK_API_KEY=secretvalue123</p>",
            "<p>Contact alice.smith@example.org for details</p>",
            "<p>Run log in .agent-runs/R313/incoming/A349-1.json</p>",
        ]
        for sample in forbidden_samples:
            with self.subTest(sample=sample):
                with self.assertRaises(SystemExit):
                    build_dev_log.check_privacy(sample)

    def test_sanitize_text_redacts_private_output_paths(self) -> None:
        from scripts import build_dev_log

        raw = (
            "Verified in `output/moves/mv42-r313/revisions.json` and "
            "`/work/embed-write/output/dev-log/index.html`, plus `.agent-runs/R313/round.json` "
            "and `/tmp/a338/logs/probe.jsonl`. Public doc `docs/todo.md` stays."
        )
        cleaned = build_dev_log.sanitize_text(raw)
        self.assertNotIn("output/moves/", cleaned)
        self.assertNotIn("/work/embed-write/output/", cleaned)
        self.assertNotIn(".agent-runs/", cleaned)
        self.assertNotIn("/tmp/a338/", cleaned)
        self.assertIn("[private artifact]", cleaned)
        self.assertIn("docs/todo.md", cleaned)
        build_dev_log.check_privacy(cleaned)

    def test_validate_output_dir_refuses_tracked_repo_paths(self) -> None:
        from scripts import build_dev_log

        with self.assertRaises(SystemExit):
            build_dev_log.validate_output_dir(REPO_ROOT / "docs", REPO_ROOT)
        with self.assertRaises(SystemExit):
            build_dev_log.validate_output_dir(REPO_ROOT / "scripts" / "dev-log-out", REPO_ROOT)
        with self.assertRaises(SystemExit):
            build_dev_log.validate_output_dir(REPO_ROOT, REPO_ROOT)

        build_dev_log.validate_output_dir(REPO_ROOT / "output" / "dev-log-test", REPO_ROOT)

        with tempfile.TemporaryDirectory() as tmp:
            build_dev_log.validate_output_dir(pathlib.Path(tmp) / "site", REPO_ROOT)

    def test_validate_repo_root_refuses_private_or_invalid_inputs(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            with self.assertRaises(SystemExit):
                build_dev_log.build_dev_log(
                    repo_root=tmp_path,
                    out_dir=tmp_path / "out",
                    template_dir=_resolve_template_dir(tmp_path),
                )
            fake_private = tmp_path / "output" / "moves"
            fake_private.mkdir(parents=True)
            with self.assertRaises(SystemExit):
                build_dev_log.build_dev_log(
                    repo_root=fake_private,
                    out_dir=tmp_path / "out2",
                    template_dir=_resolve_template_dir(tmp_path),
                )

    def test_end_to_end_build_deterministic_template_and_shell(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out1 = tmp_path / "run1"
            out2 = tmp_path / "run2"

            # The build time is shown on the page, so a reproducible build fixes it.
            res1 = build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out1,
                template_dir=tpl_dir,
                built_at="2026-12-18T23:00:00Z",
            )
            res2 = build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out2,
                template_dir=tpl_dir,
                built_at="2026-12-18T23:00:00Z",
            )

            html1 = (out1 / "index.html").read_bytes()
            html2 = (out2 / "index.html").read_bytes()
            self.assertEqual(html1, html2, "Two runs must produce byte-identical index.html")
            self.assertEqual(res1["index_sha256"], res2["index_sha256"])

            # Template CSS and JS copied verbatim matching template sha256s.
            self.assertEqual(_sha256(out1 / "report.css"), _sha256(tpl_dir / "report.css"))
            self.assertEqual(_sha256(out1 / "report.js"), _sha256(tpl_dir / "report.js"))
            self.assertEqual(res1["report_css_sha256"], _sha256(tpl_dir / "report.css"))
            self.assertEqual(res1["report_js_sha256"], _sha256(tpl_dir / "report.js"))

            html_text = html1.decode("utf-8")
            build_dev_log.check_privacy(html_text)

            for required in (
                'href="report.css"',
                '<header id="bar">',
                'id="toc-btn"',
                'id="theme"',
                'id="progress"',
                '<main class="paper doc">',
                '<header class="titleblock">',
                '<section class="abstract" data-nonum>',
                '<div class="kpis">',
                '<div class="tw">',
                '<span class="chip',
                '<script src="report.js"></script>',
            ):
                self.assertIn(required, html_text, f"Missing required template shell piece: {required}")

            self.assertNotIn("<style", html_text.lower())
            self.assertNotRegex(html_text, r'<script\s+src="https?://')

            # Zero hand-typed section numbers in <h2> / <h3> headings.
            headings = re.findall(r"<h[23][^>]*>(.*?)</h[23]>", html_text, flags=re.DOTALL)
            self.assertGreaterEqual(len(headings), 3)
            for h in headings:
                plain = re.sub(r"<[^>]+>", "", h).strip()
                self.assertNotRegex(
                    plain,
                    r"^\d+(\.\d+)?[\.\s]",
                    f"Heading must not contain hand-typed section number: {plain!r}",
                )

    def test_d113_addendum_hard_length_cut_and_dropped_appendix(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "addendum-size"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=tpl_dir,
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")

            # 1. Hard byte ceiling: <= 12,400 bytes UTF-8 (<= 20% of PR #1483's 62,029 B).
            self.assertLessEqual(
                len(html_bytes),
                12400,
                f"index.html is {len(html_bytes)} bytes; must be <= 12,400 bytes (D-113 Addendum)",
            )

            # 2. Hard total rendered word ceiling: <= 1,200 words (<= 20% of PR #1483's 6,409 words).
            body_m = re.search(r"<body\b[^>]*>(.*)</body>", html_text, flags=re.DOTALL)
            self.assertIsNotNone(body_m)
            assert body_m is not None
            total_words = _rendered_words(body_m.group(1), include_svg=True)
            self.assertLessEqual(
                len(total_words),
                1200,
                f"Total rendered words = {len(total_words)}; must be <= 1,200 (D-113 Addendum)",
            )

            # 3. Hard main visible prose ceiling outside <details>: <= 500 words.
            main_m = re.search(r'<main class="paper doc">(.*?)</main>', html_text, flags=re.DOTALL)
            self.assertIsNotNone(main_m)
            assert main_m is not None
            main_without_details = re.sub(
                r"<details\b[^>]*>.*?</details>",
                " ",
                main_m.group(1),
                flags=re.DOTALL,
            )
            main_prose_words = _rendered_words(main_without_details, include_svg=False)
            self.assertLessEqual(
                len(main_prose_words),
                500,
                f"Main visible prose words = {len(main_prose_words)}; must be <= 500 (D-113 Addendum)",
            )

            # 4. Bloated 5-table Appendix is dropped; at most ONE tiny collapsed <details> (<= 10 lines).
            for dropped in (
                'id="app-provenance"',
                'id="tab-gates"',
                'id="tab-phases"',
                'id="tab-readings"',
                'id="tab-decisions"',
                'id="tab-log"',
            ):
                self.assertNotIn(dropped, html_text, f"Bloated Appendix element {dropped} must be dropped")

            details_blocks = re.findall(r"<details\b[^>]*>(.*?)</details>", html_text, flags=re.DOTALL)
            self.assertLessEqual(
                len(details_blocks),
                1,
                f"Expected at most 1 tiny collapsed <details> pointer, found {len(details_blocks)}",
            )
            if details_blocks:
                non_empty_lines = [ln for ln in details_blocks[0].splitlines() if ln.strip()]
                self.assertLessEqual(
                    len(non_empty_lines),
                    10,
                    f"Collapsed <details> provenance pointer must be <= 10 lines, got {len(non_empty_lines)}",
                )

    def test_d113_addendum_zero_vanity_metrics_in_main_view(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "vanity-check"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=tpl_dir,
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            main_m = re.search(r'<main class="paper doc">(.*?)</main>', html_text, flags=re.DOTALL)
            self.assertIsNotNone(main_m)
            assert main_m is not None
            main_html = main_m.group(1)
            main_text = " ".join(_rendered_words(main_html, include_svg=True))

            vanity_patterns = (
                ("PR number", r"#\d{2,}\b"),
                ("commit/SHA hex hash", r"\b[0-9a-f]{7,}\b"),
                ("test-suite total", r"\b\d[\d,]*\s+tests?\b"),
                ("Ran N tests", r"\bRan\s+\d+\s+tests?\b"),
                ("gq lease ID", r"\blease\s+[0-9a-f]{6,12}\b"),
                ("R313 part diary", r"\bR313\s+part\s+\d+\b"),
                ("CI pass count", r"\bCI\s+pass"),
            )
            for label, pat in vanity_patterns:
                with self.subTest(vanity=label):
                    self.assertIsNone(
                        re.search(pat, main_text, re.IGNORECASE),
                        f"Main view must not contain vanity metric ({label}): matched {pat!r}",
                    )
            # Also check raw HTML has no PR numbers or 7+ hex SHAs (ensures CSS vars, not hex colors).
            self.assertIsNone(re.search(r"#14\d\d\b", main_html), "Main HTML must not contain PR #14xx")
            self.assertIsNone(re.search(r"\b[0-9a-f]{7,}\b", main_html), "Main HTML must not contain 7+ hex SHAs")

    def test_d113_addendum_two_light_dark_safe_inline_svg_plots(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "svg-check"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=tpl_dir,
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")

            figures = re.findall(
                r'<figure\b[^>]*id="([^"]+)"[^>]*>(.*?)</figure>',
                html_text,
                flags=re.DOTALL,
            )
            fig_map = dict(figures)
            self.assertIn("fig-north-star", fig_map, "Missing North Star SVG figure (#fig-north-star)")
            self.assertIn("fig-burndown", fig_map, "Missing Backlog Burndown SVG figure (#fig-burndown)")

            for fig_id in ("fig-north-star", "fig-burndown"):
                fig_html = fig_map[fig_id]
                svg_m = re.search(r"<svg\b[^>]*>.*?</svg>", fig_html, flags=re.DOTALL)
                self.assertIsNotNone(svg_m, f"Missing inline <svg> inside #{fig_id}")
                assert svg_m is not None
                svg_src = svg_m.group(0)

                # Valid XML markup.
                root = ET.fromstring(svg_src)
                self.assertTrue(root.tag.endswith("svg"))
                self.assertIn("viewBox", root.attrib, f"SVG #{fig_id} must set viewBox")
                self.assertEqual(root.attrib.get("role"), "img", f"SVG #{fig_id} must set role='img'")
                self.assertTrue(root.attrib.get("aria-label"), f"SVG #{fig_id} must set aria-label")

                # Light/dark-safe: never force white background via class="plot" or hardcoded black/white text fills.
                self.assertNotIn('class="plot"', svg_src, f"SVG #{fig_id} must not use class='plot' (forces #fff bg)")
                self.assertNotRegex(
                    svg_src,
                    r'(?:fill|stroke)="(?:#000|#000000|#fff|#ffffff|black|white)"',
                    f"SVG #{fig_id} must not use hardcoded black/white fills or strokes",
                )
                self.assertIn("var(--", svg_src, f"SVG #{fig_id} must use report.css CSS custom properties")
                self.assertRegex(
                    svg_src,
                    r"(?:max-width:\s*100%|width:\s*100%)",
                    f"SVG #{fig_id} must be responsive",
                )
                self.assertIn("<figcaption>", fig_html, f"Figure #{fig_id} must have a <figcaption>")

            # Plot 1 (North Star) includes 0.60 bar + LLM ceiling & small-model MV labels (incl. MV-71..MV-78, MV-82, MV-84).
            ns_svg = fig_map["fig-north-star"]
            for tok in (
                "0.60",
                "MV-42",
                "MV-63",
                "MV-64",
                "MV-67",
                "MV-71",
                "MV-73",
                "MV-78",
                "MV-69",
                "MV-70",
                "MV-72",
                "MV-74",
                "MV-75",
                "MV-76",
                "MV-80",
                "MV-81",
                "MV-82",
                "MV-84",
            ):
                self.assertIn(tok, ns_svg, f"North Star plot missing {tok!r}")
            for val_tok in (">0.65<", ">0.73<", ">0.93<"):
                self.assertIn(val_tok, ns_svg, f"North Star plot missing endpoint label {val_tok!r}")

            # Plot 2 (Backlog burndown) includes Total / Open / Done labels and polyline/path.
            bd_svg = fig_map["fig-burndown"]
            self.assertIn("Total", bd_svg)
            self.assertIn("Open", bd_svg)
            self.assertIn("Done", bd_svg)
            self.assertRegex(bd_svg, r"<(?:polyline|path)\b", "Burndown SVG must draw trend lines")

    @staticmethod
    def _todo_snapshot(total: int, done: int, date_str: str) -> str:
        return (
            "# TODO\n\n## Subsystem documents\n\n"
            "| Doc | Subsystem | Tasks | `[A]` | `[H]` | `[A→H]` | Done |\n"
            "|---|---|---|---|---|---|---|\n"
            f"| `todo-01.md` | Sub | {total} | {total} | 0 | 0 | {done} |\n"
            f"| **Total** | | **{total}** | **{total}** | **0** | **0** | **{done}** |\n\n"
            "## Recent progress\n\n"
            f"- **R313 ({date_str}):** Snapshot.\n"
        )

    @staticmethod
    def _run_git(
        repo: pathlib.Path, *args: str, env_extra: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        import os

        env = os.environ.copy()
        env.update(
            {
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.invalid",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.invalid",
            }
        )
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )

    def _init_multi_day_repo(self, repo_dir: pathlib.Path) -> None:
        (repo_dir / "docs").mkdir(parents=True)
        self._run_git(repo_dir, "init", "-q")
        commits = [
            ("2026-12-10T10:00:00Z", 40, 10, "day 1"),
            ("2026-12-11T09:00:00Z", 45, 15, "day 2 morning"),
            ("2026-12-11T18:00:00Z", 48, 20, "day 2 evening"),
            ("2026-12-12T12:00:00Z", 50, 25, "day 3"),
        ]
        for ts, total, done, msg in commits:
            (repo_dir / "docs" / "todo.md").write_text(
                self._todo_snapshot(total, done, ts[:10]), encoding="utf-8"
            )
            self._run_git(repo_dir, "add", "docs/todo.md")
            self._run_git(
                repo_dir,
                "commit",
                "-q",
                "-m",
                msg,
                env_extra={"GIT_AUTHOR_DATE": ts, "GIT_COMMITTER_DATE": ts},
            )

    def test_backlog_history_git_extraction_and_no_git_fallback(self) -> None:
        from scripts import build_dev_log

        history = build_dev_log.parse_backlog_history(REPO_ROOT)
        self.assertGreaterEqual(len(history), 1, "Expected at least 1 backlog history point from REPO_ROOT")
        shallow_proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--is-shallow-repository"],
            capture_output=True,
            text=True,
            check=False,
        )
        if shallow_proc.returncode == 0 and shallow_proc.stdout.strip() == "false":
            self.assertGreaterEqual(len(history), 10, "Expected multi-day backlog history from full tracked git log")
        dates = [pt["date"] for pt in history]
        self.assertEqual(dates, sorted(set(dates)), "History dates must be unique and ascending")
        for pt in history:
            self.assertGreater(pt["total"], 0)
            self.assertGreaterEqual(pt["done"], 0)
            self.assertEqual(pt["open"], pt["total"] - pt["done"])

        # Deterministic multi-day extraction + same-day deduplication in an isolated temp git repo.
        with tempfile.TemporaryDirectory() as tmp:
            multi_repo = pathlib.Path(tmp) / "multi-day-repo"
            self._init_multi_day_repo(multi_repo)
            multi_history = build_dev_log.parse_backlog_history(multi_repo)
            self.assertEqual(
                multi_history,
                [
                    {"date": "2026-12-10", "total": 40, "done": 10, "open": 30},
                    {"date": "2026-12-11", "total": 48, "done": 20, "open": 28},
                    {"date": "2026-12-12", "total": 50, "done": 25, "open": 25},
                ],
            )
            multi_dates = [pt["date"] for pt in multi_history]
            self.assertEqual(multi_dates, sorted(set(multi_dates)))

        # Clean fallback when .git is absent in a temp directory.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_repo = pathlib.Path(tmp) / "no-git-repo"
            (tmp_repo / "docs").mkdir(parents=True)
            (tmp_repo / "docs" / "todo.md").write_text(
                "# TODO\n\n## Subsystem documents\n\n"
                "| Doc | Subsystem | Tasks | `[A]` | `[H]` | `[A→H]` | Done |\n"
                "|---|---|---|---|---|---|---|\n"
                "| `todo-01.md` | Sub | 50 | 40 | 5 | 5 | 20 |\n"
                "| **Total** | | **50** | **40** | **5** | **5** | **20** |\n\n"
                "## Recent progress\n\n"
                "- **R313, part 1 (2026-12-15):** Snapshot test.\n",
                encoding="utf-8",
            )
            (tmp_repo / "docs" / "decisions.md").write_text(
                "# Decisions\n\n## D-113 — Test (2026-12-15)\n- **Ruling:** Keep concise.\n",
                encoding="utf-8",
            )
            fallback = build_dev_log.parse_backlog_history(tmp_repo)
            self.assertEqual(len(fallback), 1)
            self.assertEqual(fallback[0]["total"], 50)
            self.assertEqual(fallback[0]["done"], 20)
            self.assertEqual(fallback[0]["open"], 30)

            # A whole build without `.git`: the pinned docs state with this one-point backlog.
            full_repo = _copy_fixture(pathlib.Path(tmp) / "no-git-full")
            shutil.copyfile(tmp_repo / "docs" / "todo.md", full_repo / "docs" / "todo.md")
            self.assertFalse((full_repo / ".git").exists())
            out_dir = pathlib.Path(tmp) / "out"
            build_dev_log.build_dev_log(
                repo_root=full_repo,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(pathlib.Path(tmp)),
            )
            rendered = (out_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn('id="fig-burndown"', rendered)
            # The caption names the source only; the counts are in the legend and in the tile.
            self.assertIn('<span class="lbl">Figure 2.</span> docs/todo.md.</figcaption>', rendered)
            self.assertIn('<span class="v">20 / 50</span>', rendered)
            self.assertIn("30 open</div>", rendered)
            bd_m = re.search(r'<figure[^>]*id="fig-burndown"[^>]*>.*?(<svg\b.*?</svg>)', rendered, flags=re.DOTALL)
            self.assertIsNotNone(bd_m)
            assert bd_m is not None
            ET.fromstring(bd_m.group(1))

    def test_backlog_history_shallow_clone_fresh_checkout(self) -> None:
        from unittest import mock

        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            origin_repo = tmp_path / "origin"
            self._init_multi_day_repo(origin_repo)

            shallow_repo = tmp_path / "shallow"
            subprocess.run(
                ["git", "clone", "-q", "--depth", "1", f"file://{origin_repo}", str(shallow_repo)],
                check=True,
                capture_output=True,
                text=True,
            )
            is_shallow = self._run_git(shallow_repo, "rev-parse", "--is-shallow-repository").stdout.strip()
            self.assertEqual(is_shallow, "true")

            shallow_history = build_dev_log.parse_backlog_history(shallow_repo)
            self.assertEqual(
                shallow_history,
                [{"date": "2026-12-12", "total": 50, "done": 25, "open": 25}],
            )

            # Verify test_backlog_history_git_extraction_and_no_git_fallback passes when REPO_ROOT is shallow.
            with mock.patch(f"{__name__}.REPO_ROOT", shallow_repo):
                self.test_backlog_history_git_extraction_and_no_git_fallback()

    def test_burndown_svg_downsamples_long_history_and_bounds_html_bytes(self) -> None:
        import datetime as dt

        from scripts import build_dev_log

        todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
        readings = build_dev_log.parse_audited_readings(DOCS)

        start = dt.date(2026, 9, 1)
        long_history = [
            {
                "date": (start + dt.timedelta(days=i)).isoformat(),
                "total": 100 + 2 * i,
                "done": 10 + 2 * i,
                "open": 90,
            }
            for i in range(100)
        ]

        html_text = build_dev_log.render_html(
            todo_data,
            decisions,
            readings,
            backlog_history=long_history,
        )
        html_bytes = html_text.encode("utf-8")
        self.assertLessEqual(
            len(html_bytes),
            12400,
            f"100-day history produced {len(html_bytes)} bytes; must stay <= 12,400 bytes",
        )

        bd_m = re.search(
            r'<figure[^>]*id="fig-burndown"[^>]*>.*?(<svg\b.*?</svg>)',
            html_text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(bd_m)
        assert bd_m is not None
        svg_src = bd_m.group(1)
        root = ET.fromstring(svg_src)
        polylines = [el for el in root.iter() if el.tag.endswith("polyline")]
        self.assertEqual(len(polylines), 3)
        for pl in polylines:
            pts = pl.attrib.get("points", "").split()
            self.assertEqual(len(pts), 20, f"Expected 20 downsampled points, got {len(pts)}")
        self.assertIn("Sep 1", svg_src)
        self.assertIn("Dec 9", svg_src)
        self.assertIn("+198 added / +198 done", svg_src)

    def test_burndown_svg_handles_zero_max_val_safely(self) -> None:
        from scripts import build_dev_log

        for hist in (
            [{"date": "2026-12-15", "total": 0, "done": 0, "open": 0}],
            [
                {"date": "2026-12-14", "total": 0, "done": 0, "open": 0},
                {"date": "2026-12-15", "total": 0, "done": 0, "open": 0},
            ],
        ):
            with self.subTest(points=len(hist)):
                svg_src = build_dev_log._render_burndown_svg(hist)
                root = ET.fromstring(svg_src)
                self.assertTrue(root.tag.endswith("svg"))
                self.assertIn(">50<", svg_src)

    def test_tldr_next_line_uses_dynamic_passed_gates_count(self) -> None:
        from scripts import build_dev_log

        todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
        readings = build_dev_log.parse_audited_readings(DOCS)

        modified_gates = [dict(g) for g in todo_data["gates"]]
        self.assertGreaterEqual(len(modified_gates), 1)
        modified_gates[0]["status"] = "passed"
        modified_todo = {**todo_data, "gates": modified_gates}
        total_gates = len(modified_gates)

        html_text = build_dev_log.render_html(
            modified_todo,
            decisions,
            readings,
            backlog_history=[{"date": "2026-12-15", "total": 50, "done": 20, "open": 30}],
        )
        self.assertIn(f"<strong>Next:</strong> 1/{total_gates} gates read", html_text)
        self.assertNotIn(f"<strong>Next:</strong> 0/{total_gates} gates read", html_text)

    def test_mv69_mv70_audited_metrics_and_crisp_synthetic_examples(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-63", "MV-64", "MV-65", "MV-66", "MV-67", "MV-68", "MV-69", "MV-70"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-69 audited metrics (D-112 v3 multi-head rehearsal)
        mv69 = readings["MV-69"]
        self.assertEqual(mv69["source"], "docs/discovery/d112-v3-multihead-rehearsal-results-r313.md")
        for tok in ("0.5350", "0.7758", "0.6448", "-0.0028"):
            self.assertIn(tok, mv69["reading"], f"Missing MV-69 metric {tok!r}")

        # MV-70 audited metrics (D-112 v2 midweight 1/3 per mark rehearsal)
        mv70 = readings["MV-70"]
        self.assertEqual(mv70["source"], "docs/discovery/d112-v2-midweight-rehearsal-results-r313.md")
        for tok in ("0.5272", "0.7556", "0.5775", "-0.0028"):
            self.assertIn(tok, mv70["reading"], f"Missing MV-70 metric {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv69-mv70-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            build_dev_log.check_privacy(html_text)

            # Audited MV-69, MV-70, MV-67 metrics + running MV-71 & drafted MV-72 appear.
            for tok in (
                "TL;DR",
                "LLM-built",
                "MV-67",
                "MV-69",
                "MV-70",
                "MV-71",
                "MV-72",
            ):
                self.assertIn(tok, html_text, f"Missing required metric/item {tok!r} in rendered HTML")

            # Crisp 1-line synthetic examples present (zero private corpus text).
            self.assertIn('id="sec-examples"', html_text)
            for tok in (
                "report_finding_or_observation",
                "quantified",
                "hedged",
                "cites_source",
            ):
                self.assertIn(tok, html_text, f"Missing synthetic example token {tok!r}")

            # Zero double-escaped HTML entities or literal backticks inside <strong>.
            self.assertIsNone(re.search(r"&amp;(?:amp|lt|gt|quot|#x27);", html_text))
            self.assertIsNone(re.search(r"<strong[^>]*>[^<]*`", html_text))

    def test_mv71_mv72_audited_metrics_and_mv73_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-67", "MV-68", "MV-69", "MV-70", "MV-71", "MV-72"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-71 audited D-114 controlled atomic-taxonomy test vs MV-67
        mv71 = readings["MV-71"]
        self.assertEqual(mv71["source"], "docs/discovery/d114-atomic-scheme-results-r313.md")
        for tok in ("does not support atomic hypothesis", "0.5910", "-0.0216", "0.5755", "4/12", "7/10", "4.45"):
            self.assertIn(tok, mv71["reading"], f"Missing MV-71 metric {tok!r}")

        # MV-72 audited D-112 v3 midweight (1/3 per mark) multi-head rehearsal
        mv72 = readings["MV-72"]
        self.assertEqual(mv72["source"], "docs/discovery/d112-v3-midweight-rehearsal-results-r313.md")
        for tok in ("0.4715", "0.3936", "+0.0779", "0.7866", "0.5976", "0.000e+00"):
            self.assertIn(tok, mv72["reading"], f"Missing MV-72 metric {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv71-mv72-mv73-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            build_dev_log.check_privacy(html_text)

            for tok in (
                "MV-71",
                "MV-72",
                "MV-73",
            ):
                self.assertIn(tok, html_text, f"Missing required MV-71/72/73 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-71 running", html_text)
            self.assertNotIn("MV-72 drafted", html_text)

    def test_mv73_audited_metrics_mv74_status_and_mv72_pop_regex(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-72", "MV-73", "MV-74"):
            self.assertIn(key, readings, f"Missing reading entry: {key}")

        # A418 review nit fix: MV-72 population parses directly with optional "remaining disjoint "
        mv72 = readings["MV-72"]
        self.assertIn("1,212 main sentences", mv72["population"])
        self.assertIn("14 disjoint non-MV-33 docs", mv72["population"])
        self.assertIn("5 corpus areas", mv72["population"])

        # MV-73 audited D-112 v4 selective 9R+10M hybrid on fresh 13-doc population
        mv73 = readings["MV-73"]
        self.assertEqual(mv73["source"], "docs/discovery/d112-v4-hybrid-scheme-r313.md")
        for tok in (
            "does not advance over v3",
            "0.6159",
            "+0.0033",
            "0.6151",
            "3.12%",
            "5/9",
            "4/8",
            "6/10",
            "6/9",
            "0.7126",
            "0.8674",
            "0.5312",
            "0.6835",
            "0.5235",
            "0.4753",
        ):
            self.assertIn(tok, mv73["reading"], f"Missing MV-73 metric {tok!r}")
        for tok in ("1,201", "13", "76"):
            self.assertIn(tok, mv73["population"], f"Missing MV-73 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv73-mv74-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            build_dev_log.check_privacy(html_text)

            for tok in (
                "MV-73",
                "MV-74",
            ):
                self.assertIn(tok, html_text, f"Missing required MV-73/MV-74 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-73 Step 2 running", html_text)
            self.assertNotIn("MV-74 Step 2 running", html_text)

    def test_mv74_mv75_mv76_mv77_mv79_audited_metrics_and_mv78_mv80_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-73", "MV-74", "MV-75", "MV-76", "MV-77", "MV-79", "MV-80"):
            self.assertIn(key, readings, f"Missing reading entry: {key}")

        # MV-74 audited D-112 2x pooled scaling (MV-64 + MV-67) multi-head rehearsal
        mv74 = readings["MV-74"]
        self.assertEqual(mv74["source"], "docs/discovery/d112-pooled-scaling-rehearsal-results-r313.md")
        self.assertEqual(mv74["status_label"], "Provisional")
        for tok in (
            "0.6195",
            "[0.5734, 0.6580]",
            "0.6333",
            "-0.0138",
            "0.8236",
            "0.7681",
            "0.7171",
            "0.6223",
            "+0.0786",
            "+0.0878",
            "6/9",
            "4/9",
            "0.000e+00",
        ):
            self.assertIn(tok, mv74["reading"], f"Missing MV-74 metric {tok!r}")
        for tok in ("2,432 main sentences", "24 disjoint non-MV-33 docs", "113 sections", "7 corpus areas"):
            self.assertIn(tok, mv74["population"], f"Missing MV-74 population token {tok!r}")

        # MV-75 audited Step 2 (3x pooled scaling ModernBERT-base rehearsal)
        mv75 = readings["MV-75"]
        self.assertEqual(mv75["source"], "docs/discovery/d112-pooled-3x-rehearsal-results-r313.md")
        self.assertEqual(mv75["status_label"], "Provisional")
        for tok in (
            "0.6440",
            "[0.6093, 0.6717]",
            "0.6388",
            "+0.0051",
            "8/10",
            "7/10",
            "+0.0946",
            "+0.1155",
            "0.8849",
            "0.8151",
            "0.7589",
            "0.6936",
            "0 stalls",
            "0.000e+00",
        ):
            self.assertIn(tok, mv75["reading"], f"Missing MV-75 metric {tok!r}")
        for tok in ("3,633 main sentences", "160 sections", "24 disjoint non-MV-33 docs", "7 corpus areas"):
            self.assertIn(tok, mv75["population"], f"Missing MV-75 population token {tok!r}")

        # MV-76 audited Step 2 (3x pooled scaling ModernBERT-large 395M rehearsal)
        mv76 = readings["MV-76"]
        self.assertEqual(mv76["source"], "docs/discovery/d112-pooled-3x-large-rehearsal-results-r313.md")
        self.assertEqual(mv76["status_label"], "Provisional")
        for tok in (
            "0.6911",
            "[0.6596, 0.7179]",
            "0.7037",
            "-0.0125",
            "8/10",
            "6/10",
            "+0.0472",
            "+0.0649",
            "0.8863",
            "0.8132",
            "0.7848",
            "0.7579",
            "+0.0479",
            "1 stall",
            "0.000e+00",
            "9.72 ms/sent",
        ):
            self.assertIn(tok, mv76["reading"], f"Missing MV-76 metric {tok!r}")
        for tok in ("3,633 main sentences", "160 sections", "24 disjoint non-MV-33 docs", "7 corpus areas", "31 RTX 3090 fits"):
            self.assertIn(tok, mv76["population"], f"Missing MV-76 population token {tok!r}")

        # MV-77 audited Step 2 (3x pooled ModernBERT-base + heading/para marks)
        mv77 = readings["MV-77"]
        self.assertEqual(mv77["source"], "docs/discovery/d112-pooled-3x-marks-rehearsal-results-r313.md")
        self.assertEqual(mv77["status_label"], "Provisional")
        for tok in (
            "0.6449",
            "[0.6090, 0.6758]",
            "0.6434",
            "+0.0015",
            "8/10",
            "6/10",
            "+0.0009",
            "[-0.0158, +0.0152]",
            "0/11",
            "-0.0506",
            "[-0.0849, -0.0095]",
            "0.8886",
            "0.6594",
            "0 stalls",
            "0.000e+00",
        ):
            self.assertIn(tok, mv77["reading"], f"Missing MV-77 metric {tok!r}")
        for tok in ("3,633 main sentences", "160 sections", "24 disjoint non-MV-33 docs", "7 corpus areas", "30 RTX 3090 fits"):
            self.assertIn(tok, mv77["population"], f"Missing MV-77 population token {tok!r}")

        # MV-79 audited Step 2 (nested-CV binary-mark threshold calibration on MV-75 & MV-76)
        mv79 = readings["MV-79"]
        self.assertEqual(mv79["source"], "docs/discovery/d112-mark-threshold-calibration-results-r313.md")
        self.assertEqual(mv79["status_label"], "Provisional")
        for tok in (
            "7/7",
            "safe across passing marks",
            "quantified 0.8863 -> 0.8886 [+0.0023]",
            "0.7048",
            "0.7657",
            "+0.0609",
            "0.7579",
            "0.7906",
            "+0.0327",
            "0.6817",
            "0.7078",
            "+0.0262",
            "0.7848",
            "0.8054",
            "+0.0206",
            "0.1850",
            "0.3416",
            "0.2855",
            "0.3755",
            "0.1516",
        ):
            self.assertIn(tok, mv79["reading"], f"Missing MV-79 metric {tok!r}")
        for tok in ("3,633", "24 disjoint non-MV-33 docs", "0 GPU fits", "0.00 USD"):
            self.assertIn(tok, mv79["population"], f"Missing MV-79 population token {tok!r}")

        # MV-80 audited Step 2 (3x pooled ModernBERT-large role-2x 2:1 loss-weight rehearsal)
        mv80 = readings["MV-80"]
        self.assertEqual(mv80["source"], "docs/discovery/d112-pooled-3x-large-role2x-rehearsal-results-r313.md")
        self.assertEqual(mv80["status_label"], "Provisional")
        for tok in ("reject_role2x_keep_mv76_1to1", "0.6914", "+0.0002", "-0.0532", "-0.0621", "0.8588"):
            self.assertIn(tok, mv80["reading"], f"Missing MV-80 metric {tok!r}")
        for tok in ("3,633 main sentences", "160 sections", "24 disjoint non-MV-33 docs", "7 corpus areas"):
            self.assertIn(tok, mv80["population"], f"Missing MV-80 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv77-mv80-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            build_dev_log.check_privacy(html_text)

            for tok in (
                "Best student (MV-84)",
                "MV-76",
                "ModernBERT",
                "0.7037",
                "MV-75",
                "MV-78",
                "2,404",
                "I9",
            ):
                self.assertIn(tok, html_text, f"Missing required MV-76..MV-80/CI/Track-E token {tok!r} in rendered HTML")

            # Figures without a word left the table (R313/A624, R313/A629): MV-79's calibration and the rows
            # of MV-67/71/73 and MV-76/80/81, which Figure 1 draws. Their records are in the pointer.
            table = " ".join(" ".join(cell) for cell in self._table_rows(html_text).items())
            for gone in ("MV-79", "0.8886", "0.7657", "D-114", "0.5755", "9R+10M", "0.6151", "2:1", "0.3611", "+0.2972", "MV-67", "MV-76", "0.6126", "0.6911"):
                self.assertNotIn(gone, table)
            self.assertIn("MV-42–MV-123", html_text)

            # Provenance pointer & status reflect audited OOD-01 & MV-42–MV-98, with MV-99 & MV-100 Step 2 running.
            self.assertIn(
                FIXTURE_POINTER,
                html_text,
            )
            self.assertNotIn("MV-42–MV-87 audited; MV-84 5× large Step 2 running; MV-88 5× base Step 1 active", html_text)
            self.assertNotIn("MV-42–MV-83 audited; MV-84 5x Step 1 running", html_text)
            self.assertNotIn("MV-80 &amp; MV-81 Step 2 running", html_text)
            self.assertNotIn("MV-78 &amp; MV-80 Step 2 running", html_text)
            self.assertNotIn("Best student (MV-76)", html_text)
            self.assertNotIn("Best student (MV-75)", html_text)
            self.assertNotIn("Best student (MV-74)", html_text)
            self.assertNotIn("MV-76 &amp; MV-77 Step 2 running", html_text)
            self.assertNotIn("MV-77 &amp; MV-78 Step 2 running", html_text)
            self.assertNotIn("MV-79 drafted", html_text)
            self.assertNotIn("MV-78 planned", html_text)
            # Nit 3: AP-06 must not be grouped under "behind I6 flags".
            self.assertIsNone(
                re.search(r"AP-06[^.<]*behind I6 flags", html_text),
                "AP-06 enforces offline-first invariant I9 and must not be grouped under 'behind I6 flags'",
            )

    def test_mv78_mv82_audited_metrics_mv81_status_and_no_unused_locals(self) -> None:
        import ast
        import inspect

        from scripts import build_dev_log

        # Carried A447 minor nit: zero unused locals in render_html (incl. mv74_marks_ci & mv75_d67).
        src = inspect.getsource(build_dev_log.render_html)
        tree = ast.parse(src)
        fn = tree.body[0]
        assert isinstance(fn, ast.FunctionDef)
        assigned: set[str] = set()
        loaded: set[str] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store):
                    assigned.add(node.id)
                elif isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
        self.assertNotIn("mv74_marks_ci", assigned)
        self.assertNotIn("mv75_d67", assigned)
        unused = {name for name in assigned - loaded if not name.startswith("_")}
        self.assertEqual(unused, set(), f"Unused locals in render_html: {sorted(unused)}")

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-78", "MV-81", "MV-82"):
            self.assertIn(key, readings, f"Missing reading entry: {key}")

        # MV-78 audited D-112 v3 2,404-sentence fresh zero-overlap scale-up batch
        mv78 = readings["MV-78"]
        self.assertEqual(mv78["source"], "docs/discovery/d112-v3-scale-batch-results-r313.md")
        self.assertEqual(mv78["status_label"], "Audited")
        for tok in (
            "partial_replication",
            "0.6525",
            "[0.5813, 0.6889]",
            "+0.0399",
            "2.31%",
            "-1.50",
            "6/8",
            "5/9",
            "0.6502",
            "0.8679",
            "0.9955",
            "0.9890",
        ):
            self.assertIn(tok, mv78["reading"], f"Missing MV-78 metric {tok!r}")
        for tok in ("2,404", "9 disjoint non-MV-33 docs", "4 corpus areas", "180 sections", "0.00 USD"):
            self.assertIn(tok, mv78["population"], f"Missing MV-78 population token {tok!r}")

        # MV-82 audited zero-shot external validation on MV-78
        mv82 = readings["MV-82"]
        self.assertEqual(mv82["source"], "docs/discovery/d112-mv78-external-eval-results-r313.md")
        self.assertEqual(mv82["status_label"], "Provisional")
        for tok in (
            "holds_externally",
            "0.7191",
            "[0.6735, 0.7539]",
            "+0.0279",
            "+0.0666",
            "0.7158",
            "+0.0032",
            "7/7",
            "0.9046",
            "0.8238",
            "0.7692",
            "0.7578",
            "0.7245",
            "0.6926",
            "0.6449",
            "0.6533",
            "large_beats_base_externally",
            "+0.0658",
            "[+0.0497, +0.0948]",
            "thresholds_transfer_safely_with_gain",
            "0.7581",
            "+0.1132",
            "0.9254",
            "0.8357",
            "0.8025",
        ):
            self.assertIn(tok, mv82["reading"], f"Missing MV-82 metric {tok!r}")
        for tok in ("2,404", "9 disjoint non-MV-33 docs", "180 sections", "0 fits", "0.00 USD"):
            self.assertIn(tok, mv82["population"], f"Missing MV-82 population token {tok!r}")

        # MV-81 audited Step 2 (3x pooled ModernBERT-large rare-mark mark_pos_weights rehearsal)
        mv81 = readings["MV-81"]
        self.assertEqual(mv81["source"], "docs/discovery/d112-pooled-3x-large-rare-posweight-rehearsal-results-r313.md")
        self.assertEqual(mv81["status_label"], "Provisional")
        for tok in ("partial_gain_needs_more_positives", "0.6942", "0.3611", "+0.2972", "-0.0018"):
            self.assertIn(tok, mv81["reading"], f"Missing MV-81 metric {tok!r}")
        for tok in ("3,633 main sentences", "160 sections", "24 disjoint non-MV-33 docs", "7 corpus areas"):
            self.assertIn(tok, mv81["population"], f"Missing MV-81 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv78-mv82-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)

            for tok in (
                "MV-78",
                "0.6525",
                "2.31%",
                "6/8",
                "5/9",
                "MV-82",
                "0.7191",
                "MV-80",
                "MV-81",
                "MV-84",
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-78/MV-82/MV-81 token {tok!r} in rendered HTML")

            # Dynamic parsing check: modified MV-78/MV-82 readings propagate to rendered HTML.
            mutated_readings = [dict(r) for r in build_dev_log.parse_audited_readings(DOCS)]
            for r in mutated_readings:
                if r["item"] == "MV-78":
                    r["reading"] = r["reading"].replace("0.6525", "0.6777")
                if r["item"] == "MV-82":
                    r["reading"] = r["reading"].replace("0.7191", "0.7444")
            todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
            mutated_html = build_dev_log.render_html(
                todo_data,
                decisions,
                mutated_readings,
                backlog_history=[{"date": "2026-12-16", "total": 455, "done": 166, "open": 289}],
            )
            self.assertIn("0.6777", mutated_html)
            self.assertIn("0.7444", mutated_html)
            self.assertIn(">0.68<", mutated_html)

    def test_mv80_mv81_mv83_audited_metrics_and_mv84_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-80", "MV-81", "MV-83"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-80 audited Step 2 (3x pooled ModernBERT-large role-2x 2:1 loss-weight rehearsal)
        mv80 = readings["MV-80"]
        self.assertEqual(mv80["source"], "docs/discovery/d112-pooled-3x-large-role2x-rehearsal-results-r313.md")
        self.assertEqual(mv80["status_label"], "Provisional")
        for tok in (
            "reject_role2x_keep_mv76_1to1",
            "0.6914",
            "[0.6554, 0.7176]",
            "+0.0002",
            "-0.0123",
            "-0.0532",
            "-0.0621",
            "0.8588",
            "0.000e+00",
        ):
            self.assertIn(tok, mv80["reading"], f"Missing MV-80 metric {tok!r}")
        for tok in ("3,633 main sentences", "24 disjoint non-MV-33 docs", "160 sections", "7 corpus areas", "0.00 USD"):
            self.assertIn(tok, mv80["population"], f"Missing MV-80 population token {tok!r}")

        # MV-81 audited Step 2 (3x pooled ModernBERT-large rare-mark mark_pos_weights rehearsal)
        mv81 = readings["MV-81"]
        self.assertEqual(mv81["source"], "docs/discovery/d112-pooled-3x-large-rare-posweight-rehearsal-results-r313.md")
        self.assertEqual(mv81["status_label"], "Provisional")
        for tok in (
            "partial_gain_needs_more_positives",
            "0.6942",
            "[0.6585, 0.7222]",
            "+0.0031",
            "7/7",
            "0.7082",
            "0.8939",
            "0.3611",
            "+0.2972",
            "0.4803",
            "-0.0018",
            "0.2837",
            "0 stalls",
            "0.000e+00",
        ):
            self.assertIn(tok, mv81["reading"], f"Missing MV-81 metric {tok!r}")
        for tok in ("3,633 main sentences", "24 disjoint non-MV-33 docs", "160 sections", "7 corpus areas", "0.00 USD"):
            self.assertIn(tok, mv81["population"], f"Missing MV-81 population token {tok!r}")

        # MV-83 audited Step 2 (D-112 v3 Stage-1 Move Structure & Sequence Discovery, G-05 precursor)
        mv83 = readings["MV-83"]
        self.assertEqual(mv83["source"], "docs/discovery/d112-structure-discovery-results-r313.md")
        self.assertEqual(mv83["status_label"], "Provisional")
        for tok in (
            "stickiness_or_position_only",
            "student_preserves_structure",
            "+0.3786",
            "+0.4534",
            "55.2%",
            "57.7%",
            "-0.0070",
            "+0.0524",
            "+0.0783",
            "0.7226",
            "0.6350",
            "0.6520",
            "0.9711",
            "0.9898",
            "+0.1730",
        ):
            self.assertIn(tok, mv83["reading"], f"Missing MV-83 metric {tok!r}")
        for tok in ("6,037", "pure CPU", "0 GPU fits", "0.00 USD"):
            self.assertIn(tok, mv83["population"], f"Missing MV-83 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv80-mv83-mv84-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)

            for tok in (
                "MV-80",
                "MV-81",
                "MV-84",
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-80/81/83/84 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-80 &amp; MV-81 Step 2 running", html_text)
            self.assertNotIn("MV-42–MV-79 &amp; MV-82 audited", html_text)

            # Dynamic parsing check: mutated MV-80/MV-81 readings move the line of Figure 1 that draws them.
            mutated_readings = [dict(r) for r in build_dev_log.parse_audited_readings(DOCS)]
            for r in mutated_readings:
                if r["item"] == "MV-80":
                    r["reading"] = r["reading"].replace("0.6914", "0.5914")
                if r["item"] == "MV-81":
                    r["reading"] = r["reading"].replace("0.6942", "0.5242")
            todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
            mutated_html = build_dev_log.render_html(
                todo_data,
                decisions,
                mutated_readings,
                backlog_history=[{"date": "2026-12-16", "total": 457, "done": 169, "open": 288}],
            )
            def student_line(page: str) -> list[str]:
                line = re.search(r'<polyline stroke="var\(--pass\)" points="([^"]*)"', page)
                assert line is not None
                return line.group(1).split()

            moved = [n for n, (a, b) in enumerate(zip(student_line(html_text), student_line(mutated_html))) if a != b]
            self.assertEqual(len(moved), 2, "the points of MV-80 and MV-81, and no other, move")

    def test_mv85_audited_placement_metrics_and_mv84_mv86_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        self.assertIn("MV-85", readings, "Missing audited reading entry: MV-85")

        # MV-85 audited Step 2 (D-112 v3 Stage-1 Paragraph Move Cohesion & Planted Misplacement Discovery)
        mv85 = readings["MV-85"]
        self.assertEqual(mv85["source"], "docs/discovery/d112-placement-discovery-results-r313.md")
        self.assertEqual(mv85["status_label"], "Provisional")
        for tok in (
            "paragraph_move_cohesion_holds",
            "marks_hurt_placement",
            "student_transfers_placement",
            "0.6971",
            "0.5835",
            "+0.2183",
            "+0.0997",
            "0.6024",
            "0.5723",
            "-0.0078",
            "-0.0064",
            "0.5970",
            "0.5920",
            "0.6220",
        ):
            self.assertIn(tok, mv85["reading"], f"Missing MV-85 metric {tok!r}")
        for tok in ("6,037", "pure CPU", "0 GPU fits", "0.00 USD"):
            self.assertIn(tok, mv85["population"], f"Missing MV-85 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv85-mv84-mv86-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                "MV-84",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-85/84/86 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-84 5× Step 1 running", html_text)
            self.assertNotIn("MV-42–MV-83 audited; MV-84 5x Step 1 running", html_text)

    def test_mv86_audited_placement_rival_metrics_and_mv84_mv87_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        self.assertIn("MV-86", readings, "Missing audited reading entry: MV-86")

        # MV-86 audited Step 2 (D-112 v3 Stage-1 Topical-Rival & Hybrid Placement Discovery per D-040 item 4)
        mv86 = readings["MV-86"]
        self.assertEqual(mv86["source"], "docs/discovery/d112-placement-rival-results-r313.md")
        self.assertEqual(mv86["status_label"], "Provisional")
        for tok in (
            "topic_beats_role",
            "roles_redundant_or_marginal_vs_topic",
            "student_hybrid_neutral_or_mixed_externally",
            "0.8318",
            "0.6971",
            "+0.1348",
            "0.7885",
            "0.5835",
            "+0.2051",
            "+0.1871",
            "+0.2273",
            "+0.0028",
            "-0.0013",
            "-0.0001",
            "+0.0002",
            "+0.0003",
        ):
            self.assertIn(tok, mv86["reading"], f"Missing MV-86 metric {tok!r}")
        for tok in ("6,037", "pure CPU", "0 GPU fits", "0.00 USD"):
            self.assertIn(tok, mv86["population"], f"Missing MV-86 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv86-mv84-mv87-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                "MV-84",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-86/84/87 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-84 5× queued", html_text)
            self.assertNotIn("MV-42–MV-85 audited; MV-84 5x Step 2 queued; MV-86 Step 1 active", html_text)
            self.assertNotIn("MV-86 (rival/hybrid placement, CPU) Step 1", html_text)

    def test_mv87_audited_missing_move_metrics_mv88_status_and_a466_nits(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        self.assertIn("MV-87", readings, "Missing audited reading entry: MV-87")

        # MV-87 audited Step 2 (D-112 v3 Stage-1 Missing-Move & Section Move-Composition Discovery)
        mv87 = readings["MV-87"]
        self.assertEqual(mv87["source"], "docs/discovery/d112-missing-move-discovery-results-r313.md")
        self.assertEqual(mv87["status_label"], "Provisional")
        for tok in (
            "move_cooc_marginal_or_mixed",
            "comparable_or_mixed",
            "moves_redundant_or_marginal_vs_topic",
            "student_weak_or_mixed_externally",
            "0.7056",
            "0.8214",
            "+0.0037",
            "+0.0068",
            "+0.0017",
            "+0.0197",
            "0.6693",
            "0.5669",
            "0.5865",
            "+0.1025",
            "-0.0828",
            "+0.0116",
            "+0.0449",
            "+0.0657",
        ):
            self.assertIn(tok, mv87["reading"], f"Missing MV-87 metric {tok!r}")
        for tok in ("6,037", "pure CPU", "0 GPU fits", "0.00 USD"):
            self.assertIn(tok, mv87["population"], f"Missing MV-87 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv87-mv88-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                "MV-84",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-87/84/88 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-42–MV-86 audited; MV-84 5x Step 2 running; MV-87 Step 1 active", html_text)
            self.assertNotIn("MV-87 (missing-move, CPU) Step 1", html_text)

            # PR #1542 nit 1: no <td class="n">—</td> in #tab-trajectory.
            self.assertNotIn('<td class="n">—</td>', html_text)

            # PR #1542 nit 2: exercise _parse_single_reading on temp mutated markdown files for MV-86 & MV-87.
            tmp_repo = tmp_path / "mutated-repo"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # Mutated MV-86 markdown file
            mv86_rel = "docs/discovery/d112-placement-rival-results-r313.md"
            mv86_src = (DOCS / mv86_rel).read_text(encoding="utf-8")
            mv86_muts = (
                ("topic_beats_role", "topic_crushes_role"),
                ("roles_redundant_or_marginal_vs_topic", "roles_add_tiny_gain"),
                ("student_hybrid_neutral_or_mixed_externally", "student_hybrid_positive_ext"),
                ("0.6971", "0.6111"),
                ("0.5835", "0.5111"),
                ("0.8318", "0.8444"),
                ("0.7885", "0.7999"),
                ("+0.1348", "+0.1555"),
                ("+0.2051", "+0.2222"),
                ("+0.0028", "+0.0041"),
                ("-0.0013", "-0.0029"),
                ("+0.1871", "+0.1991"),
                ("+0.2273", "+0.2333"),
                ("-0.0001", "-0.0007"),
                ("+0.0002", "+0.0009"),
                ("+0.0003", "+0.0044"),
            )
            mv86_mut_text = mv86_src
            for old, new in mv86_muts:
                self.assertIn(old, mv86_mut_text, f"Expected {old!r} in MV-86 source markdown")
                mv86_mut_text = mv86_mut_text.replace(old, new)
            (tmp_repo / mv86_rel).write_text(mv86_mut_text, encoding="utf-8")
            parsed_mv86 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-86", "path": mv86_rel, "kind": "placement_rival", "scope": "Mutated MV-86"},
            )
            self.assertIsNotNone(parsed_mv86)
            assert parsed_mv86 is not None
            for old, new in mv86_muts:
                self.assertIn(new, parsed_mv86["reading"], f"Mutated MV-86 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv86["reading"], f"Stale MV-86 literal {old!r} leaked into reading")

            # Mutated MV-87 markdown file
            mv87_rel = "docs/discovery/d112-missing-move-discovery-results-r313.md"
            mv87_src = (DOCS / mv87_rel).read_text(encoding="utf-8")
            mv87_muts = (
                ("move_cooc_marginal_or_mixed", "move_cooc_mutated_verdict"),
                ("comparable_or_mixed", "comparable_mutated_verdict"),
                ("moves_redundant_or_marginal_vs_topic", "moves_mutated_vs_topic"),
                ("student_weak_or_mixed_externally", "student_mutated_ext"),
                ("0.7056", "0.7111"),
                ("0.8214", "0.8333"),
                ("+0.0037", "+0.0042"),
                ("+0.0068", "+0.0079"),
                ("+0.0017", "+0.0023"),
                ("+0.0197", "+0.0211"),
                ("0.6693", "0.6888"),
                ("0.5669", "0.5555"),
                ("0.5865", "0.5999"),
                ("+0.1025", "+0.1144"),
                ("-0.0828", "-0.0911"),
                ("+0.0116", "+0.0133"),
                ("+0.0449", "+0.0488"),
                ("+0.0657", "+0.0712"),
            )
            mv87_mut_text = mv87_src
            for old, new in mv87_muts:
                self.assertIn(old, mv87_mut_text, f"Expected {old!r} in MV-87 source markdown")
                mv87_mut_text = mv87_mut_text.replace(old, new)
            (tmp_repo / mv87_rel).write_text(mv87_mut_text, encoding="utf-8")
            parsed_mv87 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-87", "path": mv87_rel, "kind": "missing_move_discovery", "scope": "Mutated MV-87"},
            )
            self.assertIsNotNone(parsed_mv87)
            assert parsed_mv87 is not None
            for old, new in mv87_muts:
                self.assertIn(new, parsed_mv87["reading"], f"Mutated MV-87 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv87["reading"], f"Stale MV-87 literal {old!r} leaked into reading")

    def test_mv84_mv89_audited_metrics_and_mv88_step2_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-84", "MV-89"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-84 audited Step 2 (5x pooled ModernBERT-large 395M multi-head rehearsal)
        mv84 = readings["MV-84"]
        self.assertEqual(mv84["source"], "docs/discovery/d112-pooled-5x-large-rehearsal-results-r313.md")
        self.assertEqual(mv84["status_label"], "Provisional")
        for tok in (
            "scales_beyond_3x",
            "0.7257",
            "[0.6890, 0.7517]",
            "7/7",
            "0.7647..0.9328",
            "0.9328",
            "0.4589",
            "0.5671",
            "0.9773",
            "0.2044",
            "0.2752",
            "+0.0225",
            "+0.0195",
            "0 stalls",
            "0 replacements",
            "15 base shared fits",
            "7.885e-08",
            "38.86",
        ):
            self.assertIn(tok, mv84["reading"], f"Missing MV-84 metric {tok!r}")
        for tok in ("6,037 main sentences", "24 disjoint non-MV-33 docs", "327 sections", "7 corpus areas", "15 RTX 3090 fits", "0.00 USD"):
            self.assertIn(tok, mv84["population"], f"Missing MV-84 population token {tok!r}")

        # MV-89 audited Step 2 (G-04.4 / LY-03 fast-layer role confidence calibration & selective triage)
        mv89 = readings["MV-89"]
        self.assertEqual(mv89["source"], "docs/discovery/d112-confidence-triage-discovery-results-r313.md")
        self.assertEqual(mv89["status_label"], "Provisional")
        for tok in (
            "confidence_flags_disagreements_moderately",
            "0.7769",
            "0.7762",
            "temp_scaling_improves_calibration",
            "0.0651",
            "0.0170",
            "0.0552",
            "0.0301",
            "triage_lifts_accepted_quality_externally",
            "0.6911",
            "0.8113",
            "0.7191",
            "0.8215",
            "60.33%",
            "9.98%",
            "0.8511",
            "max_prob_matches_or_beats_alternatives",
        ):
            self.assertIn(tok, mv89["reading"], f"Missing MV-89 metric {tok!r}")
        for tok in ("6,037", "pure CPU", "0 GPU fits", "0.00 USD"):
            self.assertIn(tok, mv89["population"], f"Missing MV-89 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv84-mv89-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                "Best student (MV-84)",
                "MV-84",
                "0.7257",
                "0.9328",
                # Finding 3 of the review of PR #1703: what each figure is compared with, and whose it is.
                "<td>+0.0225/+0.0195 vs 3×</td>",
                "5× · MV-76: 0.7191 ext (0.7037)</div>",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-84/MV-89/MV-88 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-84 5× large Step 2 running", html_text)
            self.assertNotIn("MV-88 5× base Step 1 active", html_text)
            self.assertNotIn("Best student (MV-76)", html_text)

            # Dynamic parsing check on temp mutated markdown files for MV-84 & MV-89.
            tmp_repo = tmp_path / "mutated-mv84-mv89"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # Mutated MV-84 markdown file
            mv84_rel = "docs/discovery/d112-pooled-5x-large-rehearsal-results-r313.md"
            mv84_src = (DOCS / mv84_rel).read_text(encoding="utf-8")
            mv84_muts = (
                ("scales_beyond_3x", "scales_strong_5x_mutated"),
                ("0.7257", "0.7512"),
                ("0.9328", "0.9511"),
                ("0.7647", "0.7811"),
                ("0.4589", "0.4912"),
                ("0.5671", "0.6123"),
                ("0.9773", "0.9844"),
                ("0.2044", "0.2333"),
                ("0.2752", "0.3111"),
                ("+0.0225", "+0.0315"),
                ("+0.0195", "+0.0285"),
                ("38.8612", "34.1234"),
            )
            mv84_mut_text = mv84_src
            for old, new in mv84_muts:
                self.assertIn(old, mv84_mut_text, f"Expected {old!r} in MV-84 source markdown")
                mv84_mut_text = mv84_mut_text.replace(old, new)
            (tmp_repo / mv84_rel).write_text(mv84_mut_text, encoding="utf-8")
            parsed_mv84 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-84", "path": mv84_rel, "kind": "rehearsal", "scope": "Mutated MV-84"},
            )
            self.assertIsNotNone(parsed_mv84)
            assert parsed_mv84 is not None
            for old, new in mv84_muts:
                chk_new = "34.12" if old == "38.8612" else new
                chk_old = "38.86" if old == "38.8612" else old
                self.assertIn(chk_new, parsed_mv84["reading"], f"Mutated MV-84 value {chk_new!r} did not parse dynamically")
                self.assertNotIn(chk_old, parsed_mv84["reading"], f"Stale MV-84 literal {chk_old!r} leaked into reading")

            # Mutated MV-89 markdown file
            mv89_rel = "docs/discovery/d112-confidence-triage-discovery-results-r313.md"
            mv89_src = (DOCS / mv89_rel).read_text(encoding="utf-8")
            mv89_muts = (
                ("confidence_flags_disagreements_moderately", "confidence_flags_mutated"),
                ("temp_scaling_improves_calibration", "temp_scaling_mutated"),
                ("triage_lifts_accepted_quality_externally", "triage_lifts_mutated"),
                ("max_prob_matches_or_beats_alternatives", "max_prob_mutated"),
                ("0.7769", "0.7911"),
                ("0.7762", "0.7888"),
                ("0.0651", "0.0722"),
                ("0.0170", "0.0144"),
                ("0.0552", "0.0611"),
                ("0.0301", "0.0255"),
                ("0.8113", "0.8311"),
                ("0.8215", "0.8422"),
                ("0.6033", "0.6255"),
                ("0.0998", "0.0888"),
                ("0.8511", "0.8711"),
            )
            mv89_mut_text = mv89_src
            for old, new in mv89_muts:
                self.assertIn(old, mv89_mut_text, f"Expected {old!r} in MV-89 source markdown")
                mv89_mut_text = mv89_mut_text.replace(old, new)
            (tmp_repo / mv89_rel).write_text(mv89_mut_text, encoding="utf-8")
            parsed_mv89 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-89", "path": mv89_rel, "kind": "confidence_triage", "scope": "Mutated MV-89"},
            )
            self.assertIsNotNone(parsed_mv89)
            assert parsed_mv89 is not None
            for old, new in mv89_muts:
                if old == "0.6033":
                    chk_old, chk_new = "60.33%", "62.55%"
                elif old == "0.0998":
                    chk_old, chk_new = "9.98%", "8.88%"
                else:
                    chk_old, chk_new = old, new
                self.assertIn(chk_new, parsed_mv89["reading"], f"Mutated MV-89 value {chk_new!r} did not parse dynamically")
                self.assertNotIn(chk_old, parsed_mv89["reading"], f"Stale MV-89 literal {chk_old!r} leaked into reading")

            # Dynamic render_html propagation for mutated MV-84 & MV-89 readings (incl. SVG endpoints).
            mutated_readings = [
                parsed_mv84 if r["item"] == "MV-84" else (parsed_mv89 if r["item"] == "MV-89" else dict(r))
                for r in build_dev_log.parse_audited_readings(DOCS)
            ]
            todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
            mutated_html = build_dev_log.render_html(
                todo_data,
                decisions,
                mutated_readings,
                backlog_history=[{"date": "2026-12-16", "total": 462, "done": 174, "open": 288}],
            )
            for tok in (
                "0.7512",
                "0.9511",
                ">0.75<",
                ">0.95<",
            ):
                self.assertIn(tok, mutated_html, f"Mutated MV-84/MV-89 token {tok!r} did not propagate to rendered HTML")

    def test_mv90_mv91_audited_operational_metrics_and_active_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-90", "MV-91"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-90 audited Step 2 (5x MV-84 full 10-head G-04.2/G-04.4/LY-03/LY-07 operational discovery)
        mv90 = readings["MV-90"]
        self.assertEqual(mv90["source"], "docs/discovery/d112-5x-g04-operational-discovery-results-r313.md")
        self.assertEqual(mv90["status_label"], "Provisional")
        for tok in (
            "5x_improves_triage_over_3x",
            "all_passing_heads_within_g04_bounds",
            "temp_scaling_hurts_passing_marks",
            "single_seed_tradeoff_uncertain",
            "0.2145",
            "0.0600",
            "+0.0594",
            "-0.0154",
            "0.6455",
        ):
            self.assertIn(tok, mv90["reading"], f"Missing MV-90 metric {tok!r}")
        for tok in ("6,037", "pure CPU", "0 GPU fits", "0.00 USD"):
            self.assertIn(tok, mv90["population"], f"Missing MV-90 population token {tok!r}")

        # MV-91 audited Step 2 (5x MV-84 & BGE-M3 G-05 operational & D-091 derived signals discovery)
        mv91 = readings["MV-91"]
        self.assertEqual(mv91["source"], "docs/discovery/d112-5x-g05-operational-discovery-results-r313.md")
        self.assertEqual(mv91["status_label"], "Provisional")
        for tok in (
            "placement_below_g05_operational_bar",
            "0.1415",
            "30.08",
            "0.0732",
            "missing_move_signal_real_but_below_g05_bar",
            "+0.0540",
            "[+0.0282, +0.0748]",
            "0.8356",
            "4.54",
            "0.2703",
            "derived_signals_faithful_but_high_volume",
            "0.7226",
            "55.67",
        ):
            self.assertIn(tok, mv91["reading"], f"Missing MV-91 metric {tok!r}")
        for tok in ("6,037", "pure CPU", "0 GPU fits", "0.00 USD"):
            self.assertIn(tok, mv91["population"], f"Missing MV-91 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv90-mv91-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                "OOD-01",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-90/MV-91/active token {tok!r} in rendered HTML")

            self.assertNotIn("MV-42–MV-89 audited; MV-88 5× base Step 2 queued on 2×3090", html_text)

            # Dynamic parsing check on temp mutated markdown files for MV-90 & MV-91.
            tmp_repo = tmp_path / "mutated-mv90-mv91"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # Mutated MV-90 markdown file
            mv90_rel = "docs/discovery/d112-5x-g04-operational-discovery-results-r313.md"
            mv90_src = (DOCS / mv90_rel).read_text(encoding="utf-8")
            mv90_muts = (
                ("5x_improves_triage_over_3x", "5x_triage_mutated"),
                ("all_passing_heads_within_g04_bounds", "passing_heads_mutated"),
                ("temp_scaling_hurts_passing_marks", "temp_scaling_marks_mutated"),
                ("single_seed_tradeoff_uncertain", "single_seed_mutated"),
                ("0.2145", "0.2233"),
                ("0.0600", "0.0711"),
                ("+0.0594", "+0.0688"),
                ("-0.0154", "-0.0211"),
                ("0.6455", "0.6677"),
            )
            mv90_mut_text = mv90_src
            for old, new in mv90_muts:
                self.assertIn(old, mv90_mut_text, f"Expected {old!r} in MV-90 source markdown")
                mv90_mut_text = mv90_mut_text.replace(old, new)
            (tmp_repo / mv90_rel).write_text(mv90_mut_text, encoding="utf-8")
            parsed_mv90 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-90", "path": mv90_rel, "kind": "g04_operational", "scope": "Mutated MV-90"},
            )
            self.assertIsNotNone(parsed_mv90)
            assert parsed_mv90 is not None
            for old, new in mv90_muts:
                self.assertIn(new, parsed_mv90["reading"], f"Mutated MV-90 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv90["reading"], f"Stale MV-90 literal {old!r} leaked into reading")

            # Mutated MV-91 markdown file
            mv91_rel = "docs/discovery/d112-5x-g05-operational-discovery-results-r313.md"
            mv91_src = (DOCS / mv91_rel).read_text(encoding="utf-8")
            mv91_muts = (
                ("placement_below_g05_operational_bar", "placement_mutated_verdict"),
                ("missing_move_signal_real_but_below_g05_bar", "missing_move_mutated_verdict"),
                ("derived_signals_faithful_but_high_volume", "derived_signals_mutated_verdict"),
                ("0.1415", "0.1888"),
                ("30.08", "24.44"),
                ("0.0732", "0.0911"),
                ("+0.0540", "+0.0677"),
                ("[+0.0282, +0.0748]", "[+0.0311, +0.0899]"),
                ("0.8356", "0.8511"),
                ("4.54", "3.22"),
                ("0.2703", "0.3122"),
                ("0.7226", "0.7444"),
                ("55.67", "42.11"),
            )
            mv91_mut_text = mv91_src
            for old, new in mv91_muts:
                self.assertIn(old, mv91_mut_text, f"Expected {old!r} in MV-91 source markdown")
                mv91_mut_text = mv91_mut_text.replace(old, new)
            (tmp_repo / mv91_rel).write_text(mv91_mut_text, encoding="utf-8")
            parsed_mv91 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-91", "path": mv91_rel, "kind": "g05_operational", "scope": "Mutated MV-91"},
            )
            self.assertIsNotNone(parsed_mv91)
            assert parsed_mv91 is not None
            for old, new in mv91_muts:
                self.assertIn(new, parsed_mv91["reading"], f"Mutated MV-91 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv91["reading"], f"Stale MV-91 literal {old!r} leaked into reading")

    def test_mv93_audited_rescue_metrics_headroom_and_active_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        self.assertIn("MV-93", readings, "Missing audited reading entry: MV-93")

        # MV-93 audited Step 2 (5x MV-84 & BGE-M3 G-05 operational rescue & contextual grounding discovery)
        mv93 = readings["MV-93"]
        self.assertEqual(mv93["source"], "docs/discovery/d112-5x-g05-operational-rescue-results-r313.md")
        self.assertEqual(mv93["status_label"], "Provisional")
        for tok in (
            "placement_unrescued_confirm_slow_layer",
            "0.1524",
            "28.50",
            "missing_move_high_precision_subset_viable",
            "len_gated_ge8",
            "206",
            "+0.0428",
            "[+0.0118, +0.0715]",
            "0.9266",
            "0.3862",
            "1.12",
            "unsupported_still_high_volume_needs_slow_layer",
            "C5_high_conf",
            "15.58",
            "4.5",
            "0.6857",
            "[0.5865, 0.7454]",
        ):
            self.assertIn(tok, mv93["reading"], f"Missing MV-93 metric {tok!r}")
        for tok in ("6,037", "pure CPU", "0 GPU fits", "0.00 USD"):
            self.assertIn(tok, mv93["population"], f"Missing MV-93 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv93-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            # PR #1558 nit 2: reclaim >= 300 B headroom under the 12,400 B ceiling.
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                "OOD-01",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-93/active token {tok!r} in rendered HTML")

            self.assertNotIn("OOD-01 Step 1 in D-034 repair", html_text)
            self.assertNotIn("MV-42–MV-91 audited", html_text)

            # Dynamic parsing check on temp mutated markdown fixture for MV-93.
            tmp_repo = tmp_path / "mutated-mv93"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)
            mv93_rel = "docs/discovery/d112-5x-g05-operational-rescue-results-r313.md"
            mv93_src = (DOCS / mv93_rel).read_text(encoding="utf-8")
            mv93_muts = (
                ("placement_unrescued_confirm_slow_layer", "placement_rescue_mutated_verdict"),
                ("missing_move_high_precision_subset_viable", "missing_move_rescue_mutated_verdict"),
                ("unsupported_still_high_volume_needs_slow_layer", "unsupported_rescue_mutated_verdict"),
                ("0.1524", "0.1944"),
                ("28.50", "21.33"),
                ("`206` secs", "`214` secs"),
                ("+0.0428", "+0.0599"),
                ("`+0.0118`, `+0.0715`", "`+0.0222`, `+0.0888`"),
                ("0.9266", "0.9411"),
                ("0.3862", "0.4255"),
                ("`1.12` [`0.50`, `1.96`]", "`0.98` [`0.45`, `1.70`]"),
                ("`15.58` | `4.5`", "`12.34` | `3.5`"),
                ("`0.6857` [`0.5865`, `0.7454`]", "`0.7123` [`0.6111`, `0.7888`]"),
            )
            mv93_mut_text = mv93_src
            for old, new in mv93_muts:
                self.assertIn(old, mv93_mut_text, f"Expected {old!r} in MV-93 source markdown")
                mv93_mut_text = mv93_mut_text.replace(old, new)
            (tmp_repo / mv93_rel).write_text(mv93_mut_text, encoding="utf-8")
            parsed_mv93 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-93", "path": mv93_rel, "kind": "g05_rescue", "scope": "Mutated MV-93"},
            )
            self.assertIsNotNone(parsed_mv93)
            assert parsed_mv93 is not None
            for old, new in (
                ("placement_unrescued_confirm_slow_layer", "placement_rescue_mutated_verdict"),
                ("missing_move_high_precision_subset_viable", "missing_move_rescue_mutated_verdict"),
                ("unsupported_still_high_volume_needs_slow_layer", "unsupported_rescue_mutated_verdict"),
                ("0.1524", "0.1944"),
                ("28.50", "21.33"),
                ("206", "214"),
                ("+0.0428", "+0.0599"),
                ("[+0.0118, +0.0715]", "[+0.0222, +0.0888]"),
                ("0.9266", "0.9411"),
                ("0.3862", "0.4255"),
                ("1.12", "0.98"),
                ("15.58", "12.34"),
                ("4.5", "3.5"),
                ("0.6857", "0.7123"),
                ("[0.5865, 0.7454]", "[0.6111, 0.7888]"),
            ):
                self.assertIn(new, parsed_mv93["reading"], f"Mutated MV-93 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv93["reading"], f"Stale MV-93 literal {old!r} leaked into reading")

    def test_ood01_mv94_mv95_audited_metrics_headroom_and_active_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("OOD-01", "MV-94", "MV-95"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # OOD-01 audited Step 2b (D-116 cross-domain public OOD evaluation of audited 5x MV-84)
        ood01 = readings["OOD-01"]
        self.assertEqual(ood01["source"], "docs/discovery/d116-public-ood-eval-results-r313.md")
        self.assertEqual(ood01["status_label"], "Provisional")
        for tok in (
            "ood_teachers_reliable",
            "strong_ood_generalization",
            "0.7337",
            "[0.7049, 0.7596]",
            "all_7_passing_marks_generalize",
            "0.7756..0.8951",
            "stem_vs_prose_gap_uncertain",
            "0.7517",
            "0.6509",
            "0.8134",
        ):
            self.assertIn(tok, ood01["reading"], f"Missing OOD-01 metric {tok!r}")
        for tok in ("3,322", "40 public docs", "0.00 USD"):
            self.assertIn(tok, ood01["population"], f"Missing OOD-01 population token {tok!r}")

        # MV-94 audited Step 2 (D-112 two-layer slow-layer local LLM verifier discovery)
        mv94 = readings["MV-94"]
        self.assertEqual(mv94["source"], "docs/discovery/d112-two-layer-slow-verifier-results-r313.md")
        self.assertEqual(mv94["status_label"], "Provisional")
        for tok in (
            "slow_layer_fails_to_rescue_placement",
            "gemma-26b",
            "2.4×",
            "0.3388",
            "10.17",
            "70.8%",
            "ablation_signal_weak_or_null",
            "+0.1757",
            "0.5870",
            "slow_layer_unsupported_unrescued_or_insensitive",
            "54%",
            "7.17",
        ):
            self.assertIn(tok, mv94["reading"], f"Missing MV-94 metric {tok!r}")
        for tok in ("6,037", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv94["population"], f"Missing MV-94 population token {tok!r}")

        # MV-95 audited Step 2 (D-112 5x base vs large deployment frontier)
        mv95 = readings["MV-95"]
        self.assertEqual(mv95["source"], "docs/discovery/d112-5x-base-vs-large-deployment-frontier-results-r313.md")
        self.assertEqual(mv95["status_label"], "Provisional")
        for tok in (
            "deploy_large_k1",
            "67.28",
            "40.55",
            "base_clears_g04_bounds_with_wider_triage_gap",
            "-12.43 pp",
            "base_oof_beats_bge_but_trails_large",
            "-0.0549",
            "base_k3_or_k1_unlocks_100ms_budget",
        ):
            self.assertIn(tok, mv95["reading"], f"Missing MV-95 metric {tok!r}")
        for tok in ("6,037", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv95["population"], f"Missing MV-95 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "ood01-mv94-mv95-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                "OOD-01",
                "0.7337",
                "0.7756..0.8951",
                "0.7517",
                "0.6509",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required OOD-01/MV-94/MV-95/active token {tok!r} in rendered HTML")

            self.assertNotIn("MV-42–MV-93 audited; OOD-01 running on 2×3090", html_text)
            self.assertNotIn("OOD-01 running", html_text)
            self.assertNotIn("MV-92/MV-88 queued", html_text)

            # Dynamic parsing check on temp mutated markdown fixtures for OOD-01, MV-94, and MV-95.
            tmp_repo = tmp_path / "mutated-ood01-mv94-mv95"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # 1) Mutated OOD-01 markdown fixture
            ood_rel = "docs/discovery/d116-public-ood-eval-results-r313.md"
            ood_src = (DOCS / ood_rel).read_text(encoding="utf-8")
            ood_muts = (
                ("strong_ood_generalization", "strong_ood_mutated_verdict"),
                ("all_7_passing_marks_generalize", "all_7_marks_mutated_verdict"),
                ("stem_vs_prose_gap_uncertain", "stem_prose_mutated_verdict"),
                ("0.7337", "0.7612"),
                ("[0.7049, 0.7596]", "[0.7211, 0.7899]"),
                ("0.7756", "0.7811"),
                ("0.8951", "0.9123"),
                ("0.7517", "0.7744"),
                ("0.6509", "0.6822"),
                ("0.8134", "0.8455"),
            )
            ood_mut_text = ood_src
            for old, new in ood_muts:
                self.assertIn(old, ood_mut_text, f"Expected {old!r} in OOD-01 source markdown")
                ood_mut_text = ood_mut_text.replace(old, new)
            (tmp_repo / ood_rel).write_text(ood_mut_text, encoding="utf-8")
            parsed_ood01 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "OOD-01", "path": ood_rel, "kind": "ood_eval", "scope": "Mutated OOD-01"},
            )
            self.assertIsNotNone(parsed_ood01)
            assert parsed_ood01 is not None
            for old, new in (
                ("strong_ood_generalization", "strong_ood_mutated_verdict"),
                ("all_7_passing_marks_generalize", "all_7_marks_mutated_verdict"),
                ("stem_vs_prose_gap_uncertain", "stem_prose_mutated_verdict"),
                ("0.7337", "0.7612"),
                ("[0.7049, 0.7596]", "[0.7211, 0.7899]"),
                ("0.7756..0.8951", "0.7811..0.9123"),
                ("0.7517", "0.7744"),
                ("0.6509", "0.6822"),
                ("0.8134", "0.8455"),
            ):
                self.assertIn(new, parsed_ood01["reading"], f"Mutated OOD-01 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_ood01["reading"], f"Stale OOD-01 literal {old!r} leaked into reading")

            # 2) Mutated MV-94 markdown fixture
            mv94_rel = "docs/discovery/d112-two-layer-slow-verifier-results-r313.md"
            mv94_src = (DOCS / mv94_rel).read_text(encoding="utf-8")
            mv94_muts = (
                ("slow_layer_fails_to_rescue_placement", "slow_place_mutated_verdict"),
                ("ablation_signal_weak_or_null", "ablation_mutated_verdict"),
                ("slow_layer_unsupported_unrescued_or_insensitive", "slow_unsup_mutated_verdict"),
                ("0.3388", "0.4111"),
                ("10.1667", "8.4200"),
                ("70.77%", "76.40%"),
                ("+0.1757", "+0.2233"),
                ("0.5870", "0.6311"),
                ("7.1667", "6.2300"),
            )
            mv94_mut_text = mv94_src
            for old, new in mv94_muts:
                self.assertIn(old, mv94_mut_text, f"Expected {old!r} in MV-94 source markdown")
                mv94_mut_text = mv94_mut_text.replace(old, new)
            (tmp_repo / mv94_rel).write_text(mv94_mut_text, encoding="utf-8")
            parsed_mv94 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-94", "path": mv94_rel, "kind": "slow_verifier", "scope": "Mutated MV-94"},
            )
            self.assertIsNotNone(parsed_mv94)
            assert parsed_mv94 is not None
            for old, new in (
                ("slow_layer_fails_to_rescue_placement", "slow_place_mutated_verdict"),
                ("ablation_signal_weak_or_null", "ablation_mutated_verdict"),
                ("slow_layer_unsupported_unrescued_or_insensitive", "slow_unsup_mutated_verdict"),
                ("2.4×", "2.9×"),
                ("0.3388", "0.4111"),
                ("10.17", "8.42"),
                ("70.8%", "76.4%"),
                ("+0.1757", "+0.2233"),
                ("0.5870", "0.6311"),
                ("54%", "60%"),
                ("7.17", "6.23"),
            ):
                self.assertIn(new, parsed_mv94["reading"], f"Mutated MV-94 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv94["reading"], f"Stale MV-94 literal {old!r} leaked into reading")

            # 3) Mutated MV-95 markdown fixture
            mv95_rel = "docs/discovery/d112-5x-base-vs-large-deployment-frontier-results-r313.md"
            mv95_src = (DOCS / mv95_rel).read_text(encoding="utf-8")
            mv95_muts = (
                ("deploy_large_k1", "deploy_base_k3_mutated"),
                ("base_clears_g04_bounds_with_wider_triage_gap", "base_g04_mutated_verdict"),
                ("base_oof_beats_bge_but_trails_large", "base_oof_mutated_verdict"),
                ("67.28", "59.14"),
                ("40.55", "35.22"),
                ("-0.1243", "-0.1088"),
                ("-0.0549", "-0.0412"),
            )
            mv95_mut_text = mv95_src
            for old, new in mv95_muts:
                self.assertIn(old, mv95_mut_text, f"Expected {old!r} in MV-95 source markdown")
                mv95_mut_text = mv95_mut_text.replace(old, new)
            (tmp_repo / mv95_rel).write_text(mv95_mut_text, encoding="utf-8")
            parsed_mv95 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-95", "path": mv95_rel, "kind": "deployment_frontier", "scope": "Mutated MV-95"},
            )
            self.assertIsNotNone(parsed_mv95)
            assert parsed_mv95 is not None
            for old, new in (
                ("deploy_large_k1", "deploy_base_k3_mutated"),
                ("base_clears_g04_bounds_with_wider_triage_gap", "base_g04_mutated_verdict"),
                ("base_oof_beats_bge_but_trails_large", "base_oof_mutated_verdict"),
                ("67.28", "59.14"),
                ("40.55", "35.22"),
                ("-12.43 pp", "-10.88 pp"),
                ("-0.0549", "-0.0412"),
            ):
                self.assertIn(new, parsed_mv95["reading"], f"Mutated MV-95 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv95["reading"], f"Stale MV-95 literal {old!r} leaked into reading")

            # Dynamic render_html propagation for mutated OOD-01, MV-94, and MV-95 readings.
            override = {"OOD-01": parsed_ood01, "MV-94": parsed_mv94, "MV-95": parsed_mv95}
            mutated_readings = [
                override.get(r["item"], dict(r))
                for r in build_dev_log.parse_audited_readings(DOCS)
            ]
            todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
            mutated_html = build_dev_log.render_html(
                todo_data,
                decisions,
                mutated_readings,
                backlog_history=[{"date": "2026-12-16", "total": 470, "done": 182, "open": 288}],
            )
            for tok in (
                "0.7612",
                "0.7811..0.9123",
                "0.7744",
                "0.6822",
            ):
                self.assertIn(tok, mutated_html, f"Mutated OOD-01/MV-94/MV-95 token {tok!r} did not propagate to rendered HTML")

    def test_mv96_mv97_mv98_audited_metrics_headroom_and_active_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-96", "MV-97", "MV-98"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-96 audited Step 2 (D-112 slow-layer local LLM verifier scaling & ensemble)
        mv96 = readings["MV-96"]
        self.assertEqual(mv96["source"], "docs/discovery/d112-slow-verifier-scaling-results-r313.md")
        self.assertEqual(mv96["status_label"], "Provisional")
        for tok in (
            "improves_over_gemma_below_g05_bar",
            "qwen4_35b",
            "0.4386",
            "+0.1540",
            "0.2886",
            "79.05%",
            "qwen38_27b",
            "0.4123",
            "ensemble_3m",
            "0.4810",
            "0.5415",
            "ablation_signal_weak_or_null",
            "0.5361/0.5288/0.5904",
            "unsupported_unrescued_or_insensitive",
            "7.17 -> 1.46–1.71 ff/doc",
        ):
            self.assertIn(tok, mv96["reading"], f"Missing MV-96 metric {tok!r}")
        for tok in ("1,943", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv96["population"], f"Missing MV-96 population token {tok!r}")

        # MV-97 audited Step 2 (D-112 self-supervised trained cross-paragraph misplacement detector)
        mv97 = readings["MV-97"]
        self.assertEqual(mv97["source"], "docs/discovery/d112-trained-misplacement-detector-results-r313.md")
        self.assertEqual(mv97["status_label"], "Provisional")
        for tok in (
            "fails_to_beat_bge",
            "0.1275",
            "hybrid_beats_both_components",
            "hybrid_trained_bge_oof",
            "0.2665",
            "+0.0973",
            "0.8600",
            "30.08 -> 17.25",
            "under_100ms_per_section",
            "19.66 ms",
            "27.52 ms",
        ):
            self.assertIn(tok, mv97["reading"], f"Missing MV-97 metric {tok!r}")
        for tok in ("5,208", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv97["population"], f"Missing MV-97 population token {tok!r}")

        # MV-98 audited Step 2 (D-112 self-supervised trained section-level missing-move detector)
        mv98 = readings["MV-98"]
        self.assertEqual(mv98["source"], "docs/discovery/d112-trained-missing-move-detector-results-r313.md")
        self.assertEqual(mv98["status_label"], "Provisional")
        for tok in (
            "fails_to_beat_hybrid_oof",
            "cooc_dominates_or_mixed",
            "hybrid_trained_cooc_oof",
            "0.8171",
            "0.8127",
            "len_gated_ge8",
            "+0.0058",
            "[+0.0015, +0.0113]",
            "2.42",
            "under_100ms_per_section",
            "18.29 ms",
            "21.45 ms",
        ):
            self.assertIn(tok, mv98["reading"], f"Missing MV-98 metric {tok!r}")
        for tok in ("293", "2,344", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv98["population"], f"Missing MV-98 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv96-mv97-mv98-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-96/MV-97/MV-98/active token {tok!r} in rendered HTML")

            self.assertNotIn("MV-96/MV-97 Step 1 freezing", html_text)
            self.assertNotIn("OOD-01 &amp; MV-42–MV-95 audited", html_text)

            # Dynamic parsing check on temp mutated markdown fixtures for MV-96, MV-97, and MV-98.
            tmp_repo = tmp_path / "mutated-mv96-mv97-mv98"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # 1) Mutated MV-96 markdown fixture
            mv96_rel = "docs/discovery/d112-slow-verifier-scaling-results-r313.md"
            mv96_src = (DOCS / mv96_rel).read_text(encoding="utf-8")
            mv96_muts = (
                ("improves_over_gemma_below_g05_bar", "slow_scaling_place_mutated"),
                ("ablation_signal_weak_or_null", "slow_scaling_abl_mutated"),
                ("unsupported_unrescued_or_insensitive", "slow_scaling_unsup_mutated"),
                ("0.4386", "0.4712"),
                ("+0.1540", "+0.1866"),
                ("0.2886", "0.3122"),
                ("0.7905", "0.8240"),
                ("0.4123", "0.4455"),
                ("0.4810", "0.5123"),
                ("0.5415", "0.5789"),
                ("0.5361", "0.5511"),
                ("0.5288", "0.5422"),
                ("0.5904", "0.6144"),
                ("7.1667", "6.8800"),
                ("1.4583", "1.2200"),
                ("1.7083", "1.5900"),
            )
            mv96_mut_text = mv96_src
            for old, new in mv96_muts:
                self.assertIn(old, mv96_mut_text, f"Expected {old!r} in MV-96 source markdown")
                mv96_mut_text = mv96_mut_text.replace(old, new)
            (tmp_repo / mv96_rel).write_text(mv96_mut_text, encoding="utf-8")
            parsed_mv96 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-96", "path": mv96_rel, "kind": "slow_verifier_scaling", "scope": "Mutated MV-96"},
            )
            self.assertIsNotNone(parsed_mv96)
            assert parsed_mv96 is not None
            for old, new in (
                ("improves_over_gemma_below_g05_bar", "slow_scaling_place_mutated"),
                ("ablation_signal_weak_or_null", "slow_scaling_abl_mutated"),
                ("unsupported_unrescued_or_insensitive", "slow_scaling_unsup_mutated"),
                ("0.4386", "0.4712"),
                ("+0.1540", "+0.1866"),
                ("0.2886", "0.3122"),
                ("79.05%", "82.40%"),
                ("0.4123", "0.4455"),
                ("0.4810", "0.5123"),
                ("0.5415", "0.5789"),
                ("0.5361/0.5288/0.5904", "0.5511/0.5422/0.6144"),
                ("7.17 -> 1.46–1.71", "6.88 -> 1.22–1.67"),
            ):
                self.assertIn(new, parsed_mv96["reading"], f"Mutated MV-96 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv96["reading"], f"Stale MV-96 literal {old!r} leaked into reading")

            # 2) Mutated MV-97 markdown fixture
            mv97_rel = "docs/discovery/d112-trained-misplacement-detector-results-r313.md"
            mv97_src = (DOCS / mv97_rel).read_text(encoding="utf-8")
            mv97_muts = (
                ("fails_to_beat_bge", "trained_misp_g05_mutated"),
                ("hybrid_beats_both_components", "trained_misp_hyb_mutated"),
                ("under_100ms_per_section", "trained_misp_lat_mutated"),
                ("0.1275", "0.1533"),
                ("0.2665", "0.2988"),
                ("+0.0973", "+0.1297"),
                ("0.8600", "0.8844"),
                ("30.0833", "28.4400"),
                ("17.2500", "14.8200"),
                ("19.6557", "17.4410"),
                ("27.5228", "24.1930"),
            )
            mv97_mut_text = mv97_src
            for old, new in mv97_muts:
                self.assertIn(old, mv97_mut_text, f"Expected {old!r} in MV-97 source markdown")
                mv97_mut_text = mv97_mut_text.replace(old, new)
            (tmp_repo / mv97_rel).write_text(mv97_mut_text, encoding="utf-8")
            parsed_mv97 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-97", "path": mv97_rel, "kind": "trained_misplacement", "scope": "Mutated MV-97"},
            )
            self.assertIsNotNone(parsed_mv97)
            assert parsed_mv97 is not None
            for old, new in (
                ("fails_to_beat_bge", "trained_misp_g05_mutated"),
                ("hybrid_beats_both_components", "trained_misp_hyb_mutated"),
                ("under_100ms_per_section", "trained_misp_lat_mutated"),
                ("0.1275", "0.1533"),
                ("0.2665", "0.2988"),
                ("+0.0973", "+0.1297"),
                ("0.8600", "0.8844"),
                ("30.08 -> 17.25", "28.44 -> 14.82"),
                ("19.66 ms", "17.44 ms"),
                ("27.52 ms", "24.19 ms"),
            ):
                self.assertIn(new, parsed_mv97["reading"], f"Mutated MV-97 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv97["reading"], f"Stale MV-97 literal {old!r} leaked into reading")

            # 3) Mutated MV-98 markdown fixture
            mv98_rel = "docs/discovery/d112-trained-missing-move-detector-results-r313.md"
            mv98_src = (DOCS / mv98_rel).read_text(encoding="utf-8")
            mv98_muts = (
                ("fails_to_beat_hybrid_oof", "trained_miss_g05_mutated"),
                ("cooc_dominates_or_mixed", "trained_miss_cooc_mutated"),
                ("under_100ms_per_section", "trained_miss_lat_mutated"),
                ("0.8171", "0.8312"),
                ("0.8127", "0.8099"),
                ("+0.0058", "+0.0114"),
                ("[+0.0015, +0.0113]", "[+0.0044, +0.0188]"),
                ("2.4167", "2.1100"),
                ("18.2920", "16.1240"),
                ("21.4510", "19.8820"),
            )
            mv98_mut_text = mv98_src
            for old, new in mv98_muts:
                self.assertIn(old, mv98_mut_text, f"Expected {old!r} in MV-98 source markdown")
                mv98_mut_text = mv98_mut_text.replace(old, new)
            (tmp_repo / mv98_rel).write_text(mv98_mut_text, encoding="utf-8")
            parsed_mv98 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-98", "path": mv98_rel, "kind": "trained_missing_move", "scope": "Mutated MV-98"},
            )
            self.assertIsNotNone(parsed_mv98)
            assert parsed_mv98 is not None
            for old, new in (
                ("fails_to_beat_hybrid_oof", "trained_miss_g05_mutated"),
                ("cooc_dominates_or_mixed", "trained_miss_cooc_mutated"),
                ("under_100ms_per_section", "trained_miss_lat_mutated"),
                ("0.8171", "0.8312"),
                ("0.8127", "0.8099"),
                ("+0.0058", "+0.0114"),
                ("[+0.0015, +0.0113]", "[+0.0044, +0.0188]"),
                ("2.42", "2.11"),
                ("18.29 ms", "16.12 ms"),
                ("21.45 ms", "19.88 ms"),
            ):
                self.assertIn(new, parsed_mv98["reading"], f"Mutated MV-98 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv98["reading"], f"Stale MV-98 literal {old!r} leaked into reading")

    def test_mv99_mv100_audited_metrics_headroom_and_active_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-99", "MV-100"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-99 audited Step 2 (D-112 MV-84-initialized ModernBERT-large cross-paragraph misplacement detector)
        mv99 = readings["MV-99"]
        self.assertEqual(mv99["source"], "docs/discovery/d112-mv84-init-misplacement-detector-results-r313.md")
        self.assertEqual(mv99["status_label"], "Provisional")
        for tok in (
            "beats_mv97_hybrid_and_gemma_below_g05_bar",
            "mv84_large_beats_mv97_base_and_bge",
            "under_100ms_per_section",
            "0.3733",
            "0.1275",
            "+0.2457",
            "0.4931",
            "0.9162",
            "6.83",
            "57.19 ms",
            "0 LLM calls",
            "25.2%",
        ):
            self.assertIn(tok, mv99["reading"], f"Missing MV-99 metric {tok!r}")
        for tok in ("5,208", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv99["population"], f"Missing MV-99 population token {tok!r}")

        # MV-100 audited Step 2 (D-112 MV-97 trained-hybrid r80 funnel & G-07.3 local-evidence grounding)
        mv100 = readings["MV-100"]
        self.assertEqual(mv100["source"], "docs/discovery/d112-mv97-funnel-and-local-grounding-results-r313.md")
        self.assertEqual(mv100["status_label"], "Provisional")
        for tok in (
            "no_gain_over_mv96_bge_funnel",
            "mv100_mv97_funnel_2m_qwen",
            "0.6851",
            "2.38",
            "0.5693",
            "two_layer_mv97_qwen2m_oof",
            "0.5747",
            "0.8095",
            "0.4146",
            "ablation_signal_weak_or_null",
            "-44.6 pp",
            "+0.2703",
            "0.5606",
            "unsupported_unrescued_or_insensitive",
            "3.83–5.92",
        ):
            self.assertIn(tok, mv100["reading"], f"Missing MV-100 metric {tok!r}")
        for tok in ("5,208", "1,430", "522", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv100["population"], f"Missing MV-100 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv99-mv100-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-99/MV-100/active token {tok!r} in rendered HTML")

            self.assertNotIn("OOD-01 &amp; MV-42–MV-98 audited", html_text)
            self.assertNotIn("MV-96, MV-97 &amp; MV-98 audited; MV-99 &amp; MV-100 running", html_text)

            # Dynamic parsing check on temp mutated markdown fixtures for MV-99 and MV-100.
            tmp_repo = tmp_path / "mutated-mv99-mv100"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # 1) Mutated MV-99 markdown fixture
            mv99_rel = "docs/discovery/d112-mv84-init-misplacement-detector-results-r313.md"
            mv99_src = (DOCS / mv99_rel).read_text(encoding="utf-8")
            mv99_muts = (
                ("beats_mv97_hybrid_and_gemma_below_g05_bar", "mv99_g05_mutated_verdict"),
                ("mv84_large_beats_mv97_base_and_bge", "mv99_solo_mutated_verdict"),
                ("under_100ms_per_section", "mv99_lat_mutated_verdict"),
                ("0.3733", "0.4122"),
                ("0.1275", "0.1411"),
                ("+0.2457", "+0.2711"),
                ("0.4931", "0.5288"),
                ("0.9162", "0.9311"),
                ("6.8333", "5.4400"),
                ("57.1911", "48.7210"),
                ("n_eval_truncated_sentences = 1,314", "n_eval_truncated_sentences = 1,042"),
            )
            mv99_mut_text = mv99_src
            for old, new in mv99_muts:
                self.assertIn(old, mv99_mut_text, f"Expected {old!r} in MV-99 source markdown")
                mv99_mut_text = mv99_mut_text.replace(old, new)
            (tmp_repo / mv99_rel).write_text(mv99_mut_text, encoding="utf-8")
            parsed_mv99 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-99", "path": mv99_rel, "kind": "mv84_init_misplacement", "scope": "Mutated MV-99"},
            )
            self.assertIsNotNone(parsed_mv99)
            assert parsed_mv99 is not None
            for old, new in (
                ("beats_mv97_hybrid_and_gemma_below_g05_bar", "mv99_g05_mutated_verdict"),
                ("mv84_large_beats_mv97_base_and_bge", "mv99_solo_mutated_verdict"),
                ("under_100ms_per_section", "mv99_lat_mutated_verdict"),
                ("0.3733", "0.4122"),
                ("0.1275", "0.1411"),
                ("+0.2457", "+0.2711"),
                ("0.4931", "0.5288"),
                ("0.9162", "0.9311"),
                ("6.83", "5.44"),
                ("57.19 ms", "48.72 ms"),
                ("25.2%", "20.0%"),
            ):
                self.assertIn(new, parsed_mv99["reading"], f"Mutated MV-99 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv99["reading"], f"Stale MV-99 literal {old!r} leaked into reading")

            # 2) Mutated MV-100 markdown fixture
            mv100_rel = "docs/discovery/d112-mv97-funnel-and-local-grounding-results-r313.md"
            mv100_src = (DOCS / mv100_rel).read_text(encoding="utf-8")
            mv100_muts = (
                ("no_gain_over_mv96_bge_funnel", "mv100_place_mutated_verdict"),
                ("ablation_signal_weak_or_null", "mv100_abl_mutated_verdict"),
                ("unsupported_unrescued_or_insensitive", "mv100_unsup_mutated_verdict"),
                ("0.6851", "0.7144"),
                ("2.3750", "1.9200"),
                ("0.5693", "0.6012"),
                ("0.5747", "0.6133"),
                ("0.8095", "0.8421"),
                ("0.4146", "0.4512"),
                ("0.6892", "0.7300"),
                ("0.2432", "0.2100"),
                ("+0.2703", "+0.3155"),
                ("0.5606", "0.6144"),
                ("5.9167", "5.1200"),
                ("3.8333", "3.2100"),
            )
            mv100_mut_text = mv100_src
            for old, new in mv100_muts:
                self.assertIn(old, mv100_mut_text, f"Expected {old!r} in MV-100 source markdown")
                mv100_mut_text = mv100_mut_text.replace(old, new)
            (tmp_repo / mv100_rel).write_text(mv100_mut_text, encoding="utf-8")
            parsed_mv100 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-100", "path": mv100_rel, "kind": "mv97_funnel_grounding", "scope": "Mutated MV-100"},
            )
            self.assertIsNotNone(parsed_mv100)
            assert parsed_mv100 is not None
            for old, new in (
                ("no_gain_over_mv96_bge_funnel", "mv100_place_mutated_verdict"),
                ("ablation_signal_weak_or_null", "mv100_abl_mutated_verdict"),
                ("unsupported_unrescued_or_insensitive", "mv100_unsup_mutated_verdict"),
                ("0.6851", "0.7144"),
                ("2.38", "1.92"),
                ("0.5693", "0.6012"),
                ("0.5747", "0.6133"),
                ("0.8095", "0.8421"),
                ("0.4146", "0.4512"),
                ("-44.6 pp", "-52.0 pp"),
                ("+0.2703", "+0.3155"),
                ("0.5606", "0.6144"),
                ("3.83–5.92", "3.21–5.12"),
            ):
                self.assertIn(new, parsed_mv100["reading"], f"Mutated MV-100 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv100["reading"], f"Stale MV-100 literal {old!r} leaked into reading")

    def test_mv101_mv103_audited_metrics_headroom_and_active_status(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-101", "MV-103"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-101 audited Step 2 (D-112 MV-84-initialized ModernBERT-large missing-move detector)
        mv101 = readings["MV-101"]
        self.assertEqual(mv101["source"], "docs/discovery/d112-mv84-init-missing-move-detector-results-r313.md")
        self.assertEqual(mv101["status_label"], "Provisional")
        for tok in (
            "beats_mv98_hybrid_below_g05_bar",
            "mv84_large_beats_mv98_base_only",
            "under_100ms_per_section",
            "hybrid_mv84_large_cooc_oof",
            "0.8187",
            "0.3078",
            "+0.0357",
            "0.9324",
            "len_gated_ge8",
            "0.8472",
            "0.3975",
            "2.46",
            "mv84_init_missing_large",
            "0.8001",
            "+0.0779",
            "0.2730",
            "+0.1624",
            "23.67 ms",
            "0 truncated",
        ):
            self.assertIn(tok, mv101["reading"], f"Missing MV-101 metric {tok!r}")
        for tok in ("293", "2,344", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv101["population"], f"Missing MV-101 population token {tok!r}")

        # MV-103 audited Step 2 (D-112 MV-99 r85 funnel & decoupled 0..10 local-grounding verifier)
        mv103 = readings["MV-103"]
        self.assertEqual(mv103["source"], "docs/discovery/d112-mv99-funnel-and-decoupled-grounding-results-r313.md")
        self.assertEqual(mv103["status_label"], "Provisional")
        for tok in (
            "beats_mv100_and_mv99_below_g05_bar",
            "two_layer_mv99_qwen2m_oof",
            "0.6620",
            "0.9311",
            "0.8143",
            "0.4634",
            "1.33",
            "mv103_mv99_funnel_2m_qwen",
            "0.6466",
            "0.7949",
            "0.5041",
            "ablation_signal_verified",
            "0.7597..0.7867",
            "+0.2973..+0.3378",
            "reduces_unsupported_to_actionable_bar",
            "9.75",
        ):
            self.assertIn(tok, mv103["reading"], f"Missing MV-103 metric {tok!r}")
        for tok in ("5,208", "1,034", "522", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv103["population"], f"Missing MV-103 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv101-mv103-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            for tok in (
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-101/MV-103/active token {tok!r} in rendered HTML")

            self.assertNotIn("OOD-01 &amp; MV-42–MV-100 audited", html_text)
            self.assertNotIn("MV-99 &amp; MV-100 audited; MV-101–MV-103 running", html_text)

            # Dynamic parsing check on temp mutated markdown fixtures for MV-101 and MV-103.
            tmp_repo = tmp_path / "mutated-mv101-mv103"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # 1) Mutated MV-101 markdown fixture
            mv101_rel = "docs/discovery/d112-mv84-init-missing-move-detector-results-r313.md"
            mv101_src = (DOCS / mv101_rel).read_text(encoding="utf-8")
            mv101_muts = (
                ("beats_mv98_hybrid_below_g05_bar", "mv101_g05_mutated_verdict"),
                ("mv84_large_beats_mv98_base_only", "mv101_solo_mutated_verdict"),
                ("under_100ms_per_section", "mv101_lat_mutated_verdict"),
                ("0.8187", "0.8344"),
                ("0.3078", "0.3311"),
                ("+0.0357", "+0.0499"),
                ("0.9324", "0.9455"),
                ("0.8472", "0.8611"),
                ("0.3975", "0.4222"),
                ("2.4583", "2.1900"),
                ("0.8001", "0.8122"),
                ("+0.0779", "+0.0901"),
                ("0.2730", "0.2955"),
                ("+0.1624", "+0.1844"),
                ("23.6650", "19.8420"),
                ("n_truncated_views = 0", "n_truncated_views = 3"),
            )
            mv101_mut_text = mv101_src
            for old, new in mv101_muts:
                self.assertIn(old, mv101_mut_text, f"Expected {old!r} in MV-101 source markdown")
                mv101_mut_text = mv101_mut_text.replace(old, new)
            (tmp_repo / mv101_rel).write_text(mv101_mut_text, encoding="utf-8")
            parsed_mv101 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-101", "path": mv101_rel, "kind": "mv84_init_missing_move", "scope": "Mutated MV-101"},
            )
            self.assertIsNotNone(parsed_mv101)
            assert parsed_mv101 is not None
            for old, new in (
                ("beats_mv98_hybrid_below_g05_bar", "mv101_g05_mutated_verdict"),
                ("mv84_large_beats_mv98_base_only", "mv101_solo_mutated_verdict"),
                ("under_100ms_per_section", "mv101_lat_mutated_verdict"),
                ("0.8187", "0.8344"),
                ("0.3078", "0.3311"),
                ("+0.0357", "+0.0499"),
                ("0.9324", "0.9455"),
                ("0.8472", "0.8611"),
                ("0.3975", "0.4222"),
                ("2.46", "2.19"),
                ("0.8001", "0.8122"),
                ("+0.0779", "+0.0901"),
                ("0.2730", "0.2955"),
                ("+0.1624", "+0.1844"),
                ("23.67 ms", "19.84 ms"),
                ("0 truncated", "3 truncated"),
            ):
                self.assertIn(new, parsed_mv101["reading"], f"Mutated MV-101 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv101["reading"], f"Stale MV-101 literal {old!r} leaked into reading")

            # 2) Mutated MV-103 markdown fixture
            mv103_rel = "docs/discovery/d112-mv99-funnel-and-decoupled-grounding-results-r313.md"
            mv103_src = (DOCS / mv103_rel).read_text(encoding="utf-8")
            mv103_muts = (
                ("beats_mv100_and_mv99_below_g05_bar", "mv103_place_mutated_verdict"),
                ("ablation_signal_verified", "mv103_abl_mutated_verdict"),
                ("reduces_unsupported_to_actionable_bar", "mv103_unsup_mutated_verdict"),
                ("0.6620", "0.6911"),
                ("0.9311", "0.9444"),
                ("0.8143", "0.8388"),
                ("0.4634", "0.4911"),
                ("1.3333", "1.1700"),
                ("0.6466", "0.6755"),
                ("0.7949", "0.8211"),
                ("0.5041", "0.5322"),
                ("0.7597", "0.7411"),
                ("0.7867", "0.8022"),
                ("+0.2973", "+0.2811"),
                ("+0.3378", "+0.3544"),
                ("9.7500", "8.6200"),
            )
            mv103_mut_text = mv103_src
            for old, new in mv103_muts:
                self.assertIn(old, mv103_mut_text, f"Expected {old!r} in MV-103 source markdown")
                mv103_mut_text = mv103_mut_text.replace(old, new)
            (tmp_repo / mv103_rel).write_text(mv103_mut_text, encoding="utf-8")
            parsed_mv103 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-103", "path": mv103_rel, "kind": "mv99_funnel_grounding", "scope": "Mutated MV-103"},
            )
            self.assertIsNotNone(parsed_mv103)
            assert parsed_mv103 is not None
            for old, new in (
                ("beats_mv100_and_mv99_below_g05_bar", "mv103_place_mutated_verdict"),
                ("ablation_signal_verified", "mv103_abl_mutated_verdict"),
                ("reduces_unsupported_to_actionable_bar", "mv103_unsup_mutated_verdict"),
                ("0.6620", "0.6911"),
                ("0.9311", "0.9444"),
                ("0.8143", "0.8388"),
                ("0.4634", "0.4911"),
                ("1.33", "1.17"),
                ("0.6466", "0.6755"),
                ("0.7949", "0.8211"),
                ("0.5041", "0.5322"),
                ("0.7597..0.7867", "0.7411..0.8022"),
                ("+0.2973..+0.3378", "+0.2811..+0.3544"),
                ("9.75", "8.62"),
            ):
                self.assertIn(new, parsed_mv103["reading"], f"Mutated MV-103 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv103["reading"], f"Stale MV-103 literal {old!r} leaked into reading")

    def test_mv104_mv102_d117_audited_metrics_headroom_and_active_status(self) -> None:
        from scripts import build_dev_log

        fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        self.assertEqual(fx_todo["spend_usd"], "3.41")
        self.assertEqual(fx_todo["cap_usd"], "50")
        self.assertEqual(fx_todo["start_floor_usd"], "48")

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-102", "MV-104"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-104 audited Step 2 (D-112 G-07.2 within-doc support retrieval & G-07.2->G-07.3 cross-para verification)
        mv104 = readings["MV-104"]
        self.assertEqual(mv104["source"], "docs/discovery/d112-g07-support-retrieval-and-cross-para-results-r313.md")
        self.assertEqual(mv104["status_label"], "Provisional")
        for tok in (
            "rerank_improves_below_g07_2_bar",
            "bm25_or_mv84_competitive_or_mixed",
            "cross_para_reduces_c5_below_10_ff",
            "hybrid_bge_bm25_evprior_oof",
            "0.6140",
            "0.7160",
            "0.7873",
            "0.6881",
            "0.8750",
            "rerank_qwen38_27b",
            "+0.1400",
            "0.5083",
            "cross_para_qwen38_27b",
            "4.63",
            "0.4595",
        ):
            self.assertIn(tok, mv104["reading"], f"Missing MV-104 metric {tok!r}")
        for tok in ("250", "74", "448", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv104["population"], f"Missing MV-104 population token {tok!r}")

        # MV-102 audited Step 2 (D-112 long-context zero-truncation & 3-seed MV-84-init misplacement detector)
        mv102 = readings["MV-102"]
        self.assertEqual(mv102["source"], "docs/discovery/d112-mv99-long-context-multiseed-misplacement-results-r313.md")
        self.assertEqual(mv102["status_label"], "Provisional")
        for tok in (
            "no_gain_over_mv99_hybrid",
            "longctx_or_multiseed_helps_alone",
            "under_100ms_k1_and_k3",
            "0 truncated sents",
            "2 windowed sections",
            "mv102_longctx_large_ens3",
            "0.4300",
            "+0.0567",
            "+0.1447",
            "hybrid_mv102_mv97_bge_oof",
            "0.5240",
            "0.9232",
            "5.08",
            "27.04 ms",
            "86.31 ms",
        ):
            self.assertIn(tok, mv102["reading"], f"Missing MV-102 metric {tok!r}")
        for tok in ("5,208", "246", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv102["population"], f"Missing MV-102 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv104-mv102-d117-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            for tok in (
                "$3.41 / $50.00 USD",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-104/MV-102/D-117 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-101 &amp; MV-103 audited; MV-102 &amp; MV-104 running", html_text)
            self.assertNotIn("1.54/20 USD", html_text)

            # Dynamic parsing check on temp mutated markdown fixtures for MV-104, MV-102, and D-117 budget.
            tmp_repo = tmp_path / "mutated-mv104-mv102-d117"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # 1) Mutated MV-104 markdown fixture
            mv104_rel = "docs/discovery/d112-g07-support-retrieval-and-cross-para-results-r313.md"
            mv104_src = (DOCS / mv104_rel).read_text(encoding="utf-8")
            mv104_muts = (
                ("rerank_improves_below_g07_2_bar", "mv104_bar_mutated_verdict"),
                ("bm25_or_mv84_competitive_or_mixed", "mv104_cmp_mutated_verdict"),
                ("cross_para_reduces_c5_below_10_ff", "mv104_rescue_mutated_verdict"),
                ("0.6140", "0.6422"),
                ("0.7160", "0.7455"),
                ("0.7873", "0.8111"),
                ("0.6881", "0.7122"),
                ("0.8750", "0.8920"),
                ("+0.1400", "+0.1622"),
                ("0.5083", "0.5311"),
                ("4.6250", "3.8750"),
                ("0.4595", "0.3811"),
            )
            mv104_mut_text = mv104_src
            for old, new in mv104_muts:
                self.assertIn(old, mv104_mut_text, f"Expected {old!r} in MV-104 source markdown")
                mv104_mut_text = mv104_mut_text.replace(old, new)
            (tmp_repo / mv104_rel).write_text(mv104_mut_text, encoding="utf-8")
            parsed_mv104 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-104", "path": mv104_rel, "kind": "g07_support_retrieval", "scope": "Mutated MV-104"},
            )
            self.assertIsNotNone(parsed_mv104)
            assert parsed_mv104 is not None
            for old, new in (
                ("rerank_improves_below_g07_2_bar", "mv104_bar_mutated_verdict"),
                ("bm25_or_mv84_competitive_or_mixed", "mv104_cmp_mutated_verdict"),
                ("cross_para_reduces_c5_below_10_ff", "mv104_rescue_mutated_verdict"),
                ("0.6140", "0.6422"),
                ("0.7160", "0.7455"),
                ("0.7873", "0.8111"),
                ("0.6881", "0.7122"),
                ("0.8750", "0.8920"),
                ("+0.1400", "+0.1622"),
                ("0.5083", "0.5311"),
                ("4.63", "3.88"),
                ("0.4595", "0.3811"),
            ):
                self.assertIn(new, parsed_mv104["reading"], f"Mutated MV-104 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv104["reading"], f"Stale MV-104 literal {old!r} leaked into reading")

            # 2) Mutated MV-102 markdown fixture
            mv102_rel = "docs/discovery/d112-mv99-long-context-multiseed-misplacement-results-r313.md"
            mv102_src = (DOCS / mv102_rel).read_text(encoding="utf-8")
            mv102_muts = (
                ("no_gain_over_mv99_hybrid", "mv102_g05_mutated_verdict"),
                ("longctx_or_multiseed_helps_alone", "mv102_longctx_mutated_verdict"),
                ("under_100ms_k1_and_k3", "mv102_lat_mutated_verdict"),
                ("n_eval_truncated_sentences = 0", "n_eval_truncated_sentences = 4"),
                ("n_eval_windowed_sections = 2", "n_eval_windowed_sections = 5"),
                ("0.4300", "0.4511"),
                ("+0.0567", "+0.0722"),
                ("+0.1447", "+0.1688"),
                ("0.5240", "0.5488"),
                ("0.9232", "0.9355"),
                ("5.0833", "4.3750"),
                ("27.0427", "24.1250"),
                ("86.3081", "79.4450"),
            )
            mv102_mut_text = mv102_src
            for old, new in mv102_muts:
                self.assertIn(old, mv102_mut_text, f"Expected {old!r} in MV-102 source markdown")
                mv102_mut_text = mv102_mut_text.replace(old, new)
            (tmp_repo / mv102_rel).write_text(mv102_mut_text, encoding="utf-8")
            parsed_mv102 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-102", "path": mv102_rel, "kind": "mv102_longctx_misplacement", "scope": "Mutated MV-102"},
            )
            self.assertIsNotNone(parsed_mv102)
            assert parsed_mv102 is not None
            for old, new in (
                ("no_gain_over_mv99_hybrid", "mv102_g05_mutated_verdict"),
                ("longctx_or_multiseed_helps_alone", "mv102_longctx_mutated_verdict"),
                ("under_100ms_k1_and_k3", "mv102_lat_mutated_verdict"),
                ("0 truncated sents", "4 truncated sents"),
                ("2 windowed sections", "5 windowed sections"),
                ("0.4300", "0.4511"),
                ("+0.0567", "+0.0722"),
                ("+0.1447", "+0.1688"),
                ("0.5240", "0.5488"),
                ("0.9232", "0.9355"),
                ("5.08", "4.38"),
                ("27.04 ms", "24.13 ms"),
                ("86.31 ms", "79.45 ms"),
            ):
                self.assertIn(new, parsed_mv102["reading"], f"Mutated MV-102 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv102["reading"], f"Stale MV-102 literal {old!r} leaked into reading")

            # 3) Mutated D-117 budget in temp docs/todo.md fixture
            todo_src = (DOCS / "docs" / "todo.md").read_text(encoding="utf-8")
            todo_mut_text, n_sub = re.subn(
                r"total cap raised `\$20 -> \$\d+` USD, no run starts whose cap could bring it above `\$\d+` USD; public open-license text ONLY per I9\): [0-9.]+ USD",
                "total cap raised `$20 -> $75` USD, no run starts whose cap could bring it above `$72` USD; public open-license text ONLY per I9): 9.87 USD",
                todo_src,
                count=1,
            )
            self.assertEqual(n_sub, 1, "Expected D-117 spend line in docs/todo.md")
            mut_todo_path = tmp_repo / "docs" / "todo.md"
            mut_todo_path.write_text(todo_mut_text, encoding="utf-8")
            mutated_todo = build_dev_log.parse_todo_md(mut_todo_path)
            self.assertEqual(mutated_todo["spend_usd"], "9.87")
            self.assertEqual(mutated_todo["cap_usd"], "75")
            self.assertEqual(mutated_todo["start_floor_usd"], "72")

            # Dynamic render_html propagation for mutated MV-104, MV-102, and D-117 budget.
            override = {"MV-104": parsed_mv104, "MV-102": parsed_mv102}
            mutated_readings = [
                override.get(r["item"], dict(r))
                for r in build_dev_log.parse_audited_readings(DOCS)
            ]
            decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
            mutated_html = build_dev_log.render_html(
                mutated_todo,
                decisions,
                mutated_readings,
                backlog_history=[{"date": "2026-12-17", "total": 482, "done": 191, "open": 291}],
            )
            for tok in (
                "$9.87 / $75.00 USD",
            ):
                self.assertIn(tok, mutated_html, f"Mutated MV-104/MV-102/D-117 token {tok!r} did not propagate to rendered HTML")

    def test_mv105_mv106_mv107_ood02_audited_metrics_headroom_and_active_status(self) -> None:
        from scripts import build_dev_log

        fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-105", "MV-106", "MV-107"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-105 audited Step 2 (D-112 two-layer MV-101 missing-move funnel -> local LLM verifier)
        mv105 = readings["MV-105"]
        self.assertEqual(mv105["source"], "docs/discovery/d112-mv101-missing-move-slow-verifier-results-r313.md")
        self.assertEqual(mv105["status_label"], "Provisional")
        for tok in (
            "no_gain_over_mv101_hybrid",
            "no_gain_on_len_gated",
            "slow_verifier_no_gain",
            "0.8106",
            "0.8187",
            "0.8397",
            "0.8472",
        ):
            self.assertIn(tok, mv105["reading"], f"Missing MV-105 metric {tok!r}")
        for tok in ("293", "2,344", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv105["population"], f"Missing MV-105 population token {tok!r}")

        # MV-106 audited Step 2 (D-112 G-06 content-controlled register-fit discovery)
        mv106 = readings["MV-106"]
        self.assertEqual(mv106["source"], "docs/discovery/d112-g06-register-fit-discovery-results-r313.md")
        self.assertEqual(mv106["status_label"], "Provisional")
        for tok in (
            "below_g06_bar",
            "topic_dominated_or_null",
            "combined_beats_profile_and_surface",
            "0.6149",
            "0.7456",
            "0.0738",
            "0.5145",
            "0.5277",
        ):
            self.assertIn(tok, mv106["reading"], f"Missing MV-106 metric {tok!r}")
        for tok in ("468", "459", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv106["population"], f"Missing MV-106 population token {tok!r}")

        # MV-107 audited Step 2 (D-112 G-08 meaning-preservation discovery)
        mv107 = readings["MV-107"]
        self.assertEqual(mv107["source"], "docs/discovery/d112-g08-meaning-preservation-discovery-results-r313.md")
        self.assertEqual(mv107["status_label"], "Provisional")
        for tok in (
            "clears_g08_bar_cross_model",
            "fast_clears_or_matches_slow",
            "all_four_subtypes_detected",
            "0.9746",
            "0.9941",
            "0.8927",
            "0.9590",
            "0.9333..1.0000",
        ):
            self.assertIn(tok, mv107["reading"], f"Missing MV-107 metric {tok!r}")
        for tok in ("238", "214", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv107["population"], f"Missing MV-107 population token {tok!r}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv105-mv106-mv107-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            for tok in (
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-105/MV-106/MV-107/OOD-02 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-102 &amp; MV-104 audited; D-117", html_text)
            self.assertNotIn(
                "MV-105 [G-05 missing], MV-106 [G-06], MV-107 [G-08] Step 2 on 3090s; OOD-02 Step 1 freezing",
                html_text,
            )

            # Dynamic parsing check on temp mutated markdown fixtures for MV-105, MV-106, and MV-107.
            tmp_repo = tmp_path / "mutated-mv105-mv106-mv107"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # 1) Mutated MV-105 markdown fixture
            mv105_rel = "docs/discovery/d112-mv101-missing-move-slow-verifier-results-r313.md"
            mv105_src = (DOCS / mv105_rel).read_text(encoding="utf-8")
            mv105_muts = (
                ("no_gain_over_mv101_hybrid", "mv105_g05_mutated_verdict"),
                ("no_gain_on_len_gated", "mv105_ge8_mutated_verdict"),
                ("slow_verifier_no_gain", "mv105_sv_mutated_verdict"),
                ("0.8106", "0.8244"),
                ("0.8187", "0.8299"),
                ("0.8397", "0.8511"),
                ("0.8472", "0.8588"),
            )
            mv105_mut_text = mv105_src
            for old, new in mv105_muts:
                self.assertIn(old, mv105_mut_text, f"Expected {old!r} in MV-105 source markdown")
                mv105_mut_text = mv105_mut_text.replace(old, new)
            (tmp_repo / mv105_rel).write_text(mv105_mut_text, encoding="utf-8")
            parsed_mv105 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-105", "path": mv105_rel, "kind": "mv105_missing_slow_verifier", "scope": "Mutated MV-105"},
            )
            self.assertIsNotNone(parsed_mv105)
            assert parsed_mv105 is not None
            for old, new in mv105_muts:
                self.assertIn(new, parsed_mv105["reading"], f"Mutated MV-105 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv105["reading"], f"Stale MV-105 literal {old!r} leaked into reading")

            # 2) Mutated MV-106 markdown fixture
            mv106_rel = "docs/discovery/d112-g06-register-fit-discovery-results-r313.md"
            mv106_src = (DOCS / mv106_rel).read_text(encoding="utf-8")
            mv106_muts = (
                ("below_g06_bar", "mv106_bar_mutated_verdict"),
                ("topic_dominated_or_null", "mv106_top_mutated_verdict"),
                ("combined_beats_profile_and_surface", "mv106_cmp_mutated_verdict"),
                ("0.6149", "0.6411"),
                ("0.7456", "0.7722"),
                ("0.0738", "0.0611"),
                ("0.5145", "0.5311"),
                ("0.5277", "0.4911"),
            )
            mv106_mut_text = mv106_src
            for old, new in mv106_muts:
                self.assertIn(old, mv106_mut_text, f"Expected {old!r} in MV-106 source markdown")
                mv106_mut_text = mv106_mut_text.replace(old, new)
            (tmp_repo / mv106_rel).write_text(mv106_mut_text, encoding="utf-8")
            parsed_mv106 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-106", "path": mv106_rel, "kind": "g06_register_fit", "scope": "Mutated MV-106"},
            )
            self.assertIsNotNone(parsed_mv106)
            assert parsed_mv106 is not None
            for old, new in mv106_muts:
                self.assertIn(new, parsed_mv106["reading"], f"Mutated MV-106 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv106["reading"], f"Stale MV-106 literal {old!r} leaked into reading")

            # 3) Mutated MV-107 markdown fixture
            mv107_rel = "docs/discovery/d112-g08-meaning-preservation-discovery-results-r313.md"
            mv107_src = (DOCS / mv107_rel).read_text(encoding="utf-8")
            mv107_muts = (
                ("clears_g08_bar_cross_model", "mv107_bar_mutated_verdict"),
                ("fast_clears_or_matches_slow", "mv107_fs_mutated_verdict"),
                ("all_four_subtypes_detected", "mv107_sub_mutated_verdict"),
                ("0.9746", "0.9811"),
                ("0.9941", "0.9966"),
                ("0.8927", "0.9111"),
                ("0.9590", "0.9688"),
                ("0.9333 (0.8864–1.0000) | 1.0000 (1.0000–1.0000)", "0.9411 (0.8864–1.0000) | 0.9922 (0.9500–1.0000)"),
            )
            mv107_mut_text = mv107_src
            for old, new in mv107_muts:
                self.assertIn(old, mv107_mut_text, f"Expected {old!r} in MV-107 source markdown")
                mv107_mut_text = mv107_mut_text.replace(old, new)
            (tmp_repo / mv107_rel).write_text(mv107_mut_text, encoding="utf-8")
            parsed_mv107 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-107", "path": mv107_rel, "kind": "g08_meaning_preservation", "scope": "Mutated MV-107"},
            )
            self.assertIsNotNone(parsed_mv107)
            assert parsed_mv107 is not None
            for old, new in (
                ("clears_g08_bar_cross_model", "mv107_bar_mutated_verdict"),
                ("fast_clears_or_matches_slow", "mv107_fs_mutated_verdict"),
                ("all_four_subtypes_detected", "mv107_sub_mutated_verdict"),
                ("0.9746", "0.9811"),
                ("0.9941", "0.9966"),
                ("0.8927", "0.9111"),
                ("0.9590", "0.9688"),
                ("0.9333..1.0000", "0.9411..0.9922"),
            ):
                self.assertIn(new, parsed_mv107["reading"], f"Mutated MV-107 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv107["reading"], f"Stale MV-107 literal {old!r} leaked into reading")


    def test_mv108_ood02_audited_metrics_headroom_and_mv109_mv110_status(self) -> None:
        import ast
        import inspect

        from scripts import build_dev_log

        fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        self.assertEqual(fx_todo["spend_usd"], "3.41")
        self.assertEqual(fx_todo["cap_usd"], "50")
        self.assertEqual(fx_todo["start_floor_usd"], "48")

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-108", "OOD-02"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-108 audited Step 2 (D-112 two-layer zero-truncation MV-102 placement funnel -> local LLM verifier)
        mv108 = readings["MV-108"]
        self.assertEqual(mv108["source"], "docs/discovery/d112-mv102-zero-trunc-funnel-placement-results-r313.md")
        self.assertEqual(mv108["status_label"], "Provisional")
        for tok in (
            "no_gain_over_mv103",
            "longctx_funnel_neutral_or_mixed",
            "two_layer_beats_funnel_only",
            "two_layer_mv102_qwen2m_oof",
            "0.6576",
            "0.7898",
            "1.3750",
            "0.4756",
            "+0.0157",
        ):
            self.assertIn(tok, mv108["reading"], f"Missing MV-108 metric {tok!r}")
        for tok in ("5,208", "246", "989", "936", "53", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv108["population"], f"Missing MV-108 population token {tok!r}")

        # OOD-02 audited Step 2 (D-117 Track 1 blinded cloud DeepSeek 3rd-judge tie-breaker on public OOD-01)
        ood02 = readings["OOD-02"]
        self.assertEqual(ood02["source"], "docs/discovery/d117-ood02-deepseek-tiebreaker-results-r313.md")
        self.assertEqual(ood02["status_label"], "Provisional")
        for tok in (
            "invalid_run",
            "blocked_by_invalid_run",
            "0.9850",
            "0.9574",
            "0.8067",
            "$1.87",
            "i9_violations=0",
            "scope_or_limitation",
            "epistemic_certainty",
            "OOD-03",
        ):
            self.assertIn(tok, ood02["reading"], f"Missing OOD-02 metric {tok!r}")
        for tok in ("40 public OOD-01 docs", "1,500", "300", "200", "deepseek-v4-pro", "$1.87", "I9"):
            self.assertIn(tok, ood02["population"], f"Missing OOD-02 population token {tok!r}")

        # Zero unused locals in render_html.
        src = inspect.getsource(build_dev_log.render_html)
        tree = ast.parse(src)
        fn_node = tree.body[0]
        assert isinstance(fn_node, ast.FunctionDef)
        assigned: set[str] = set()
        loaded: set[str] = set()
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store):
                    assigned.add(node.id)
                elif isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
        unused_locals = sorted(name for name in (assigned - loaded) if not name.startswith("_"))
        self.assertEqual(unused_locals, [], f"Unused locals in render_html: {unused_locals}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv108-ood02-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            for tok in (
                "$3.41 / $50.00 USD",
                "OOD-03",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-108/OOD-02/MV-109/MV-110 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-105–MV-107 audited; OOD-02 Step 2 live", html_text)
            self.assertNotIn("OOD-02 Step 2 ($6/$48 cap) live; MV-108 Step 1 freezing", html_text)

            # Dynamic parsing check on temp mutated markdown fixtures for MV-108 and OOD-02.
            tmp_repo = tmp_path / "mutated-mv108-ood02"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # 1) Mutated MV-108 markdown fixture
            mv108_rel = "docs/discovery/d112-mv102-zero-trunc-funnel-placement-results-r313.md"
            mv108_src = (DOCS / mv108_rel).read_text(encoding="utf-8")
            mv108_muts = (
                ("no_gain_over_mv103", "mv108_g05_mutated_verdict"),
                ("longctx_funnel_neutral_or_mixed", "mv108_lctx_mutated_verdict"),
                ("two_layer_beats_funnel_only", "mv108_tl_mutated_verdict"),
                ("0.6576", "0.6811"),
                ("0.7898", "0.8122"),
                ("1.3750", "1.1250"),
                ("0.4756", "0.4919"),
                ("+0.0157", "+0.0244"),
            )
            mv108_mut_text = mv108_src
            for old, new in mv108_muts:
                self.assertIn(old, mv108_mut_text, f"Expected {old!r} in MV-108 source markdown")
                mv108_mut_text = mv108_mut_text.replace(old, new)
            (tmp_repo / mv108_rel).write_text(mv108_mut_text, encoding="utf-8")
            parsed_mv108 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-108", "path": mv108_rel, "kind": "mv108_zero_trunc_funnel_placement", "scope": "Mutated MV-108"},
            )
            self.assertIsNotNone(parsed_mv108)
            assert parsed_mv108 is not None
            for old, new in mv108_muts:
                self.assertIn(new, parsed_mv108["reading"], f"Mutated MV-108 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv108["reading"], f"Stale MV-108 literal {old!r} leaked into reading")

            # 2) Mutated OOD-02 markdown fixture
            ood02_rel = "docs/discovery/d117-ood02-deepseek-tiebreaker-results-r313.md"
            ood02_src = (DOCS / ood02_rel).read_text(encoding="utf-8")
            ood02_muts = (
                ("`invalid_run`", "`ood02_int_mutated_verdict`"),
                ("`blocked_by_invalid_run`", "`ood02_down_mutated_verdict`"),
                ("`0.985000`", "`0.991200`"),
                ("`0.957447`", "`0.968100`"),
                ("`0.806667`", "`0.841200`"),
                ("`$1.869818`", "`$2.341200`"),
                ("| `i9_violations` | `0` |", "| `i9_violations` | `1` |"),
            )
            ood02_mut_text = ood02_src
            for old, new in ood02_muts:
                self.assertIn(old, ood02_mut_text, f"Expected {old!r} in OOD-02 source markdown")
                ood02_mut_text = ood02_mut_text.replace(old, new)
            (tmp_repo / ood02_rel).write_text(ood02_mut_text, encoding="utf-8")
            parsed_ood02 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "OOD-02", "path": ood02_rel, "kind": "ood02_deepseek_tiebreaker", "scope": "Mutated OOD-02"},
            )
            self.assertIsNotNone(parsed_ood02)
            assert parsed_ood02 is not None
            for old, new in (
                ("invalid_run", "ood02_int_mutated_verdict"),
                ("blocked_by_invalid_run", "ood02_down_mutated_verdict"),
                ("0.9850", "0.9912"),
                ("0.9574", "0.9681"),
                ("0.8067", "0.8412"),
                ("$1.87", "$2.34"),
                ("i9_violations=0", "i9_violations=1"),
            ):
                self.assertIn(new, parsed_ood02["reading"], f"Mutated OOD-02 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_ood02["reading"], f"Stale OOD-02 literal {old!r} leaked into reading")


    def test_mv109_mv110_audited_metrics_headroom_and_mv111_mv112_status(self) -> None:
        import ast
        import inspect

        from scripts import build_dev_log

        fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        self.assertEqual(fx_todo["spend_usd"], "3.41")
        self.assertEqual(fx_todo["cap_usd"], "50")
        self.assertEqual(fx_todo["start_floor_usd"], "48")

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-109", "MV-110"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # MV-109 audited Step 2 (D-112 G-06 register-fit rescue)
        mv109 = readings["MV-109"]
        self.assertEqual(mv109["source"], "docs/discovery/d112-g06-register-fit-rescue-results-r313.md")
        self.assertEqual(mv109["status_label"], "Provisional")
        for tok in (
            "rescues_g06_bar_cross_model",
            "fast_modernbert_clears_or_matches_slow",
            "content_controlled_register_signal",
            "under_100ms_per_sentence",
            "mv109_modernbert_large_oof",
            "0.8049",
            "[0.7743, 0.8349]",
            "0.6149",
            "+0.1900",
            "0.8845",
            "0.0825",
            "27.51",
            "0.5853",
            "not a G-06 pass",
        ):
            self.assertIn(tok, mv109["reading"], f"Missing MV-109 metric {tok!r}")
        for tok in ("459", "24 disjoint non-MV-33 docs", "5 MV-84 folds", "0.00 USD"):
            self.assertIn(tok, mv109["population"], f"Missing MV-109 population token {tok!r}")

        # MV-110 audited Step 2 (D-112 G-07.2 two-layer evidence-prior support retrieval rescue)
        mv110 = readings["MV-110"]
        self.assertEqual(mv110["source"], "docs/discovery/d112-g07-evprior-rerank-rescue-results-r313.md")
        self.assertEqual(mv110["status_label"], "Provisional")
        for tok in (
            "beats_mv104_below_g07_2_bar",
            "rerank_only_matches_or_beats_two_layer",
            "b2_slice_below_g07_2_bar",
            "two_layer_evprior_qwen38_oof",
            "0.6140",
            "0.6863",
            "[0.6415, 0.7500]",
            "+0.0723",
            "0.7410",
            "0.8197",
            "not a G-07 pass",
        ):
            self.assertIn(tok, mv110["reading"], f"Missing MV-110 metric {tok!r}")
        for tok in ("250", "74", "6,037", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv110["population"], f"Missing MV-110 population token {tok!r}")

        # Zero unused locals in render_html.
        src = inspect.getsource(build_dev_log.render_html)
        tree = ast.parse(src)
        fn_node = tree.body[0]
        assert isinstance(fn_node, ast.FunctionDef)
        assigned: set[str] = set()
        loaded: set[str] = set()
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store):
                    assigned.add(node.id)
                elif isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
        unused_locals = sorted(name for name in (assigned - loaded) if not name.startswith("_"))
        self.assertEqual(unused_locals, [], f"Unused locals in render_html: {unused_locals}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv109-mv110-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            for tok in (
                "OOD-03",
                "$3.41 / $50.00 USD",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-109/MV-110/MV-111/MV-112 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-108 &amp; OOD-02 audited; MV-109/110 live", html_text)
            self.assertNotIn("MV-109 [G-06] running &amp; MV-110 [G-07.2] queued", html_text)

            # Dynamic parsing check on temp mutated markdown fixtures for MV-109 and MV-110.
            tmp_repo = tmp_path / "mutated-mv109-mv110"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            # 1) Mutated MV-109 markdown fixture
            mv109_rel = "docs/discovery/d112-g06-register-fit-rescue-results-r313.md"
            mv109_src = (DOCS / mv109_rel).read_text(encoding="utf-8")
            mv109_muts = (
                ("rescues_g06_bar_cross_model", "mv109_bar_mutated_verdict"),
                ("fast_modernbert_clears_or_matches_slow", "mv109_fs_mutated_verdict"),
                ("content_controlled_register_signal", "mv109_top_mutated_verdict"),
                ("under_100ms_per_sentence", "mv109_lat_mutated_verdict"),
                ("0.8049", "0.8311"),
                ("[0.7743, 0.8349]", "[0.8011, 0.8611]"),
                ("+0.1900", "+0.2162"),
                ("0.8845", "0.9012"),
                ("0.0825", "0.0611"),
                ("27.51", "24.12"),
                ("0.5853", "0.6012"),
            )
            mv109_mut_text = mv109_src
            for old, new in mv109_muts:
                self.assertIn(old, mv109_mut_text, f"Expected {old!r} in MV-109 source markdown")
                mv109_mut_text = mv109_mut_text.replace(old, new)
            (tmp_repo / mv109_rel).write_text(mv109_mut_text, encoding="utf-8")
            parsed_mv109 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-109", "path": mv109_rel, "kind": "mv109_g06_register_rescue", "scope": "Mutated MV-109"},
            )
            self.assertIsNotNone(parsed_mv109)
            assert parsed_mv109 is not None
            for old, new in mv109_muts:
                self.assertIn(new, parsed_mv109["reading"], f"Mutated MV-109 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv109["reading"], f"Stale MV-109 literal {old!r} leaked into reading")

            # 2) Mutated MV-110 markdown fixture
            mv110_rel = "docs/discovery/d112-g07-evprior-rerank-rescue-results-r313.md"
            mv110_src = (DOCS / mv110_rel).read_text(encoding="utf-8")
            mv110_muts = (
                ("beats_mv104_below_g07_2_bar", "mv110_bar_mutated_verdict"),
                ("rerank_only_matches_or_beats_two_layer", "mv110_tl_mutated_verdict"),
                ("b2_slice_below_g07_2_bar", "mv110_b2_mutated_verdict"),
                ("0.6863", "0.7122"),
                ("[0.6415, 0.7500]", "[0.6611, 0.7711]"),
                ("+0.0723", "+0.0982"),
                ("0.7410", "0.7688"),
                ("0.8197", "0.8411"),
            )
            mv110_mut_text = mv110_src
            for old, new in mv110_muts:
                self.assertIn(old, mv110_mut_text, f"Expected {old!r} in MV-110 source markdown")
                mv110_mut_text = mv110_mut_text.replace(old, new)
            (tmp_repo / mv110_rel).write_text(mv110_mut_text, encoding="utf-8")
            parsed_mv110 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-110", "path": mv110_rel, "kind": "mv110_g07_evprior_rerank_rescue", "scope": "Mutated MV-110"},
            )
            self.assertIsNotNone(parsed_mv110)
            assert parsed_mv110 is not None
            for old, new in mv110_muts:
                self.assertIn(new, parsed_mv110["reading"], f"Mutated MV-110 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv110["reading"], f"Stale MV-110 literal {old!r} leaked into reading")


    def test_mv112_audited_metrics_headroom_and_mv113_mv114_mv111_mv115_status(self) -> None:
        import ast
        import inspect

        from scripts import build_dev_log

        fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        self.assertEqual(fx_todo["spend_usd"], "3.41")
        self.assertEqual(fx_todo["cap_usd"], "50")
        self.assertEqual(fx_todo["start_floor_usd"], "48")

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        self.assertIn("MV-112", readings, "Missing audited reading entry: MV-112")

        # MV-112 audited Step 2 (D-112 G-07.2 fine-tuned MV-84-init ModernBERT-large cross-encoder rescue)
        mv112 = readings["MV-112"]
        self.assertEqual(mv112["source"], "docs/discovery/d112-g07-modernbert-xenc-rescue-results-r313.md")
        self.assertEqual(mv112["status_label"], "Provisional")
        for tok in (
            "no_gain_over_mv110",
            "slow_llm_beats_fast_xenc_significantly",
            "b2_slice_below_g07_2_bar",
            "under_250ms_per_query",
            "two_layer_evprior_xenc_qwen2m_oof",
            "0.6930",
            "[0.6367, 0.7494]",
            "0.6863",
            "+0.0067",
            "0.4847",
            "0.5653",
            "0.7207",
            "0.8900",
            "127.08",
            "not a G-07 pass",
        ):
            self.assertIn(tok, mv112["reading"], f"Missing MV-112 metric {tok!r}")
        for tok in ("250", "74", "6,037", "24 disjoint non-MV-33 docs", "5 MV-84 folds", "0.00 USD"):
            self.assertIn(tok, mv112["population"], f"Missing MV-112 population token {tok!r}")

        # Zero unused locals in render_html.
        src = inspect.getsource(build_dev_log.render_html)
        tree = ast.parse(src)
        fn_node = tree.body[0]
        assert isinstance(fn_node, ast.FunctionDef)
        assigned: set[str] = set()
        loaded: set[str] = set()
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store):
                    assigned.add(node.id)
                elif isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
        unused_locals = sorted(name for name in (assigned - loaded) if not name.startswith("_"))
        self.assertEqual(unused_locals, [], f"Unused locals in render_html: {unused_locals}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv112-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12100,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,100 B (>= 300 B headroom)",
            )

            for tok in (
                "OOD-03",
                "$3.41 / $50.00 USD",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-112/MV-113/MV-114/MV-111/MV-115 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-109 &amp; MV-110 audited; MV-111/112 live", html_text)
            self.assertNotIn("MV-111 [G-05] Step 2 on 3090s &amp; MV-112 [G-07.2] Step 1 freezing", html_text)

            # Dynamic parsing check on temp mutated markdown fixture for MV-112.
            tmp_repo = tmp_path / "mutated-mv112"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            mv112_rel = "docs/discovery/d112-g07-modernbert-xenc-rescue-results-r313.md"
            mv112_src = (DOCS / mv112_rel).read_text(encoding="utf-8")
            mv112_muts = (
                ("no_gain_over_mv110", "mv112_bar_mutated_verdict"),
                ("slow_llm_beats_fast_xenc_significantly", "mv112_fs_mutated_verdict"),
                ("b2_slice_below_g07_2_bar", "mv112_b2_mutated_verdict"),
                ("under_250ms_per_query", "mv112_lat_mutated_verdict"),
                ("0.6930", "0.7145"),
                ("[0.6367, 0.7494]", "[0.6512, 0.7712]"),
                ("0.6863", "0.6811"),
                ("+0.0067", "+0.0334"),
                ("0.4847", "0.5122"),
                ("0.5653", "0.5899"),
                ("0.7207", "0.7511"),
                ("0.8900", "0.9125"),
                ("127.08", "114.22"),
            )
            mv112_mut_text = mv112_src
            for old, new in mv112_muts:
                self.assertIn(old, mv112_mut_text, f"Expected {old!r} in MV-112 source markdown")
                mv112_mut_text = mv112_mut_text.replace(old, new)
            (tmp_repo / mv112_rel).write_text(mv112_mut_text, encoding="utf-8")
            parsed_mv112 = build_dev_log._parse_single_reading(
                tmp_repo,
                {"item": "MV-112", "path": mv112_rel, "kind": "mv112_g07_modernbert_xenc_rescue", "scope": "Mutated MV-112"},
            )
            self.assertIsNotNone(parsed_mv112)
            assert parsed_mv112 is not None
            for old, new in mv112_muts:
                self.assertIn(new, parsed_mv112["reading"], f"Mutated MV-112 value {new!r} did not parse dynamically")
                self.assertNotIn(old, parsed_mv112["reading"], f"Stale MV-112 literal {old!r} leaked into reading")


    def test_mv111_mv113_mv114_mv115_mv116_audited_metrics_headroom_and_mv117_mv118_status(self) -> None:
        import ast
        import inspect

        from scripts import build_dev_log

        fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        self.assertEqual(fx_todo["spend_usd"], "3.41")
        self.assertEqual(fx_todo["cap_usd"], "50")
        self.assertEqual(fx_todo["start_floor_usd"], "48")

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS)}
        for key in ("MV-111", "MV-113", "MV-114", "MV-115", "MV-116"):
            self.assertIn(key, readings, f"Missing audited reading entry: {key}")

        # 1) MV-111 Amendment 1 (D-112 G-05 contrastive Stage-2 placement verifier rescue)
        mv111 = readings["MV-111"]
        self.assertEqual(mv111["source"], "docs/discovery/d112-g05-contrastive-placement-verifier-results-r313.md")
        self.assertEqual(mv111["status_label"], "Provisional")
        for tok in (
            "no_gain_over_mv108_and_mv103",
            "contrastive_neutral_or_worse_than_generic",
            "target_para_hit_below_80pct",
            "two_layer_combined_generic_plus_contrastive_oof",
            "0.6640",
            "0.8200",
            "1.1250",
            "3 false flags above",
            "0.7843",
            "0.7416",
            "not a G-05 pass",
        ):
            self.assertIn(tok, mv111["reading"], f"Missing MV-111 metric {tok!r}")
        for tok in ("5,208", "989", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv111["population"], f"Missing MV-111 population token {tok!r}")

        # 2) MV-113 (D-112 G-05 multi-seed K=3 MV-84 & doc-context missing-move rescue)
        mv113 = readings["MV-113"]
        self.assertEqual(mv113["source"], "docs/discovery/d112-g05-multiseed-docctx-missing-rescue-results-r313.md")
        self.assertEqual(mv113["status_label"], "Provisional")
        for tok in (
            "no_gain_over_mv101_hybrid",
            "no_gain_on_len_gated",
            "neither_improves_over_mv101",
            "under_100ms_k1_and_k3",
            "0.8191",
            "0.8209",
            "3.7917",
            "2.3750",
            "27.87",
            "85.13",
            "not a G-05 pass",
        ):
            self.assertIn(tok, mv113["reading"], f"Missing MV-113 metric {tok!r}")
        for tok in ("293", "2,344", "len_gated_ge8", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv113["population"], f"Missing MV-113 population token {tok!r}")

        # 3) MV-114 (D-112 G-07.3 fast-layer MV-84-init ModernBERT-large unsupported-claim ablation)
        mv114 = readings["MV-114"]
        self.assertEqual(mv114["source"], "docs/discovery/d112-g07-fast-unsupported-ablation-results-r313.md")
        self.assertEqual(mv114["status_label"], "Provisional")
        for tok in (
            "fast_clears_ablation_bar",
            "fast_matches_or_beats_slow_mv103",
            "fast_b1_unrescued_or_insensitive",
            "under_100ms_per_paragraph",
            "0.9339",
            "0.9273",
            "+0.1523",
            "14.46",
            "23.15",
            "not a G-07 pass",
        ):
            self.assertIn(tok, mv114["reading"], f"Missing MV-114 metric {tok!r}")
        for tok in ("250", "74", "374", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv114["population"], f"Missing MV-114 population token {tok!r}")

        # 4) MV-115 (D-112 G-07.2 zero-shot NLI support retrieval rescue)
        mv115 = readings["MV-115"]
        self.assertEqual(mv115["source"], "docs/discovery/d112-g07-zeroshot-nli-support-rescue-results-r313.md")
        self.assertEqual(mv115["status_label"], "Provisional")
        for tok in (
            "no_gain_over_mv110",
            "slow_llm_beats_fast_nli_significantly",
            "b2_slice_below_g07_2_bar",
            "under_250ms_per_query",
            "0.6877",
            "0.6863",
            "0.0687",
            "0.2153",
            "162.92",
            "not a G-07 pass",
        ):
            self.assertIn(tok, mv115["reading"], f"Missing MV-115 metric {tok!r}")
        for tok in ("250", "74", "9,926", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv115["population"], f"Missing MV-115 population token {tok!r}")

        # 5) MV-116 (D-112 G-07.3 zero-shot NLI unsupported-claim ablation rescue)
        mv116 = readings["MV-116"]
        self.assertEqual(mv116["source"], "docs/discovery/d112-g07-zeroshot-nli-ablation-rescue-results-r313.md")
        self.assertEqual(mv116["status_label"], "Provisional")
        for tok in (
            "zeroshot_nli_ablation_weak_or_null",
            "slow_mv103_remains_superior",
            "fast_nli_b1_unrescued_or_insensitive",
            "under_250ms_per_paragraph",
            "0.6439",
            "0.6262",
            "0.4853–0.5187",
            "137.46",
            "not a G-07 pass",
        ):
            self.assertIn(tok, mv116["reading"], f"Missing MV-116 metric {tok!r}")
        for tok in ("250", "203", "74", "374", "24 disjoint non-MV-33 docs", "0.00 USD"):
            self.assertIn(tok, mv116["population"], f"Missing MV-116 population token {tok!r}")

        # Zero unused locals in render_html.
        src = inspect.getsource(build_dev_log.render_html)
        tree = ast.parse(src)
        fn_node = tree.body[0]
        assert isinstance(fn_node, ast.FunctionDef)
        assigned: set[str] = set()
        loaded: set[str] = set()
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store):
                    assigned.add(node.id)
                elif isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
        unused_locals = sorted(name for name in (assigned - loaded) if not name.startswith("_"))
        self.assertEqual(unused_locals, [], f"Unused locals in render_html: {unused_locals}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_dir = tmp_path / "mv111-116-out"
            build_dev_log.build_dev_log(
                repo_root=DOCS,
                out_dir=out_dir,
                template_dir=_resolve_template_dir(tmp_path),
            )
            html_bytes = (out_dir / "index.html").read_bytes()
            html_text = html_bytes.decode("utf-8")
            build_dev_log.check_privacy(html_text)
            self.assertLessEqual(len(html_bytes), 12400)
            self.assertLessEqual(
                len(html_bytes),
                12150,
                f"index.html is {len(html_bytes)} B (headroom {12400 - len(html_bytes)} B); expected <= 12,150 B (>= 250 B headroom)",
            )

            for tok in (
                "OOD-03",
                "$3.41 / $50.00 USD",
                str(fx_todo["done_tasks"]),
                str(fx_todo["total_tasks"]),
                FIXTURE_POINTER,
            ):
                self.assertIn(tok, html_text, f"Missing required MV-111..MV-118 token {tok!r} in rendered HTML")

            self.assertNotIn("MV-112 audited; MV-111/113–115 live", html_text)
            self.assertNotIn("MV-113 [G-05] running;", html_text)
            # Rolled up (D-113 addendum): the TL;DR names no verdict of these older runs any more;
            # their readings keep the verdicts and Table 1 keeps the figures.
            self.assertNotIn("MV-111–116 audited; MV-117/118 live", html_text)
            for rolled_up in (
                "contrastive_neutral_or_worse_than_generic",
                "target_para_hit_below_80pct",
                "under_100ms_k1_and_k3",
                "fast_matches_or_beats_slow_mv103",
                "slow_llm_beats_fast_nli_significantly",
                "under_250ms_per_query",
                "slow_mv103_remains_superior",
                "under_250ms_per_paragraph",
            ):
                self.assertNotIn(rolled_up, html_text, f"TL;DR verdict {rolled_up!r} should be rolled up")

            # Dynamic parsing check on temp mutated markdown fixtures for MV-111, MV-113, MV-114, MV-115, MV-116.
            tmp_repo = tmp_path / "mutated-mv111-116"
            (tmp_repo / "docs" / "discovery").mkdir(parents=True)

            fixture_specs = (
                (
                    "MV-111",
                    "docs/discovery/d112-g05-contrastive-placement-verifier-results-r313.md",
                    "mv111_g05_contrastive_placement",
                    (
                        ("no_gain_over_mv108_and_mv103", "mv111_g05_mut_v"),
                        ("contrastive_neutral_or_worse_than_generic", "mv111_cvg_mut_v"),
                        ("target_para_hit_below_80pct", "mv111_hit_mut_v"),
                        ("0.6640", "0.6911"),
                        ("0.8200", "0.8444"),
                        ("1.1250", "1.0833"),
                        ("0.7843", "0.8122"),
                        ("0.7416", "0.7733"),
                    ),
                ),
                (
                    "MV-113",
                    "docs/discovery/d112-g05-multiseed-docctx-missing-rescue-results-r313.md",
                    "mv113_g05_multiseed_docctx_missing",
                    (
                        ("no_gain_over_mv101_hybrid", "mv113_full_mut_v"),
                        ("under_100ms_k1_and_k3", "mv113_lat_mut_v"),
                        ("0.8191", "0.8312"),
                        ("0.8209", "0.8345"),
                        ("3.7917", "3.4167"),
                        ("2.3750", "2.1250"),
                        ("27.8709", "24.1200"),
                        ("85.1287", "79.3400"),
                    ),
                ),
                (
                    "MV-114",
                    "docs/discovery/d112-g07-fast-unsupported-ablation-results-r313.md",
                    "mv114_g07_fast_unsupported_ablation",
                    (
                        ("fast_clears_ablation_bar", "mv114_abl_mut_v"),
                        ("fast_matches_or_beats_slow_mv103", "mv114_vs_mut_v"),
                        ("fast_b1_unrescued_or_insensitive", "mv114_b1_mut_v"),
                        ("0.9339", "0.9412"),
                        ("0.9273", "0.9355"),
                        ("+0.1523", "+0.1605"),
                        ("14.4583", "12.3410"),
                        ("23.15 ms", "19.88 ms"),
                    ),
                ),
                (
                    "MV-115",
                    "docs/discovery/d112-g07-zeroshot-nli-support-rescue-results-r313.md",
                    "mv115_g07_zeroshot_nli_support",
                    (
                        ("no_gain_over_mv110", "mv115_bar_mut_v"),
                        ("slow_llm_beats_fast_nli_significantly", "mv115_fs_mut_v"),
                        ("under_250ms_per_query", "mv115_lat_mut_v"),
                        ("0.6877", "0.7011"),
                        ("0.6863", "0.6812"),
                        ("0.0687", "0.0912"),
                        ("0.2153", "0.2444"),
                        ("162.92 ms", "148.55 ms"),
                    ),
                ),
                (
                    "MV-116",
                    "docs/discovery/d112-g07-zeroshot-nli-ablation-rescue-results-r313.md",
                    "mv116_g07_zeroshot_nli_ablation",
                    (
                        ("zeroshot_nli_ablation_weak_or_null", "mv116_abl_mut_v"),
                        ("slow_mv103_remains_superior", "mv116_vs_mut_v"),
                        ("under_250ms_per_paragraph", "mv116_lat_mut_v"),
                        ("0.6439", "0.6511"),
                        ("0.6262", "0.6344"),
                        ("0.4853", "0.4911"),
                        ("0.5187", "0.5299"),
                        ("137.46", "122.33"),
                    ),
                ),
            )

            override: dict[str, dict[str, str]] = {}
            for item, rel_path, kind, muts in fixture_specs:
                src_text = (DOCS / rel_path).read_text(encoding="utf-8")
                mut_text = src_text
                for old, new in muts:
                    self.assertIn(old, mut_text, f"Expected {old!r} in {item} source markdown")
                    mut_text = mut_text.replace(old, new)
                (tmp_repo / rel_path).write_text(mut_text, encoding="utf-8")
                parsed = build_dev_log._parse_single_reading(
                    tmp_repo,
                    {"item": item, "path": rel_path, "kind": kind, "scope": f"Mutated {item}"},
                )
                self.assertIsNotNone(parsed, f"Failed to parse mutated {item}")
                assert parsed is not None
                override[item] = parsed
                for old, new in muts:
                    # Handle 4dp -> 2dp rounded latency/B1 tokens cleanly.
                    check_new = new.replace(" ms", "")
                    if re.fullmatch(r"\d+\.\d{4}", check_new) and check_new not in parsed["reading"]:
                        check_new = f"{float(check_new):.2f}"
                    self.assertIn(check_new, parsed["reading"], f"Mutated {item} value {check_new!r} did not parse dynamically")


    _MV117_REL = "docs/discovery/d112-rd02-redundancy-vs-recap-discovery-results-r313.md"
    _MV118_REL = "docs/discovery/d112-g07-sec-context-unsupported-rescue-results-r313.md"
    _MV119_REL = "docs/discovery/d112-g07-ctx40-support-rescue-results-r313.md"
    _MV121_REL = "docs/discovery/d112-g05-nli-relocation-placement-rescue-results-r313.md"
    _MV120_REL = "docs/discovery/d112-g06-cross-family-and-corpus-ff-audit-results-r313.md"
    _MV122_REL = "docs/discovery/d119-mv122-production-checkpoint-results-r313.md"
    _OOD04_REL = "docs/discovery/d118-ood04-redundancy-generalization-results-r313.md"
    _OOD05_REL = "docs/discovery/d119-ood05-public-topup-self-consistency-results-r313.md"
    _MV125_REL = "docs/discovery/d112-mv125-factcg-published-format-rescore-results-r313.md"
    _OOD06_REL = "docs/discovery/d118-ood06-cutoff-transfer-results-r313.md"
    _MV126_REL = "docs/discovery/d119-mv126-topup-effect-results-r313.md"
    _MV128_REL = "docs/discovery/mv128-own-conclusion-results-r313.md"
    _MV127_REL = "docs/discovery/mv127-definition-round-2-results-r313.md"
    _MV127_FIRST_REL = "docs/discovery/mv127-definition-round-results-r313.md"
    _MV132_REL = "docs/discovery/mv132-judges-score-results-r313.md"
    _MV133_REL = "docs/discovery/mv133-claude-score-results-r313.md"
    _MV133_ADMISSION_REL = "docs/discovery/mv133-claude-judge-results-r313.md"
    _BM02_REL = "docs/discovery/public-checkers-results-r313.md"
    _BM06_REL = "docs/discovery/public-encoders-results-r313.md"
    _BM07_REL = "docs/discovery/public-context-results-r313.md"
    _BM08_REL = "docs/discovery/public-transforms-results-r313.md"
    _BM09_REL = "docs/discovery/public-place-results-r313.md"
    _OOD07_REL = "docs/discovery/ood07-new-paraphraser-results-r313.md"
    _MV134_REL = "docs/discovery/mv134-relabel-results-r313.md"
    _MV136_REL = "docs/discovery/mv136-limitation-mark-results-r313.md"
    _MV130_REL = "docs/discovery/mv130-claim-grounds-results-r313.md"
    _MV137_REL = "docs/discovery/mv137-short-vectors-results-r313.md"
    _OOD08_REL = "docs/discovery/ood08-uncertain-band-results-r313.md"
    _MV138_REL = "docs/discovery/mv138-role-cutoff-public-results-r313.md"
    _MV135_REL = "docs/discovery/mv135-production-results-r313.md"
    _MV141_REL = "docs/discovery/mv141-prod-ood-check-results-r313.md"
    _MV131_REL = "docs/discovery/mv131-part2b-judge-results-r313.md"
    _MV142_REL = "docs/discovery/mv142-d161-structure-placement-results-r313.md"
    _MV143_REL = "docs/discovery/mv143-hybrid-placement-results-r313.md"
    _MV144_REL = "docs/discovery/mv144-centered-pca-placement-results-r313.md"
    _MV145_REL = "docs/discovery/mv145-operational-placement-flagging-results-r313.md"
    _MV146_REL = "docs/discovery/mv146-slow-placement-flagging-results-r313.md"
    _MV147_REL = "docs/discovery/mv147-two-layer-placement-verify-results-r313.md"
    _MV148_REL = "docs/discovery/mv148-local-coherence-proposer-results-r313.md"
    _MV139_REL = "docs/discovery/mv139-limitation-page-results-r313.md"
    _MV149_REL = "docs/discovery/mv149-graded-two-layer-verify-results-r313.md"
    _MV150_REL = "docs/discovery/mv150-listwise-two-layer-verify-results-r313.md"
    _MV151_REL = "docs/discovery/mv151-xenc-placement-results-r313.md"
    _MV152_REL = "docs/discovery/mv152-comp-xenc-placement-results-r313.md"
    _MV153_REL = "docs/discovery/mv153-d161-missing-move-results-r313.md"
    _MV154_REL = "docs/discovery/mv154-limitation-redef-results-r313.md"
    _MV123_REL = "docs/discovery/d119-mv123-test-half-one-shot-eval-results-r313.md"
    _MV135_STEP2_REL = "docs/discovery/mv135-retrain-results-r313.md"
    _STAMP = "2026-12-18T23:00:00Z"

    @staticmethod
    def _paragraph(html_text: str, label: str) -> str:
        """The text of the TL;DR part `label`: its first paragraph and the unlabelled ones after it."""
        m = re.search(rf"<p><strong>{label}:?</strong>(.*?)</p>((?:\n?<p>(?!<strong>)(?:(?!</p>).)*</p>)*)", html_text, flags=re.DOTALL)
        assert m is not None, f"Missing <p><strong>{label}</strong> paragraph"
        return " ".join([m.group(1), *re.findall(r"<p>(.*?)</p>", m.group(2), flags=re.DOTALL)])

    @staticmethod
    def _table_rows(html_text: str) -> dict[str, str]:
        tab_m = re.search(r'<table id="tab-trajectory">.*?<tbody>(.*?)</tbody></table>', html_text, flags=re.DOTALL)
        assert tab_m is not None, "Missing #tab-trajectory tbody"
        rows: dict[str, str] = {}
        for row in re.findall(r"<tr>(.*?)</tr>", tab_m.group(1), flags=re.DOTALL):
            cells = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.DOTALL)
            rows[cells[0]] = " | ".join(cells[1:])
        return rows

    def _build(self, repo: pathlib.Path, out_dir: pathlib.Path, built_at: str | None = _STAMP) -> tuple[dict, str]:
        from scripts import build_dev_log

        res = build_dev_log.build_dev_log(
            repo_root=repo,
            out_dir=out_dir,
            template_dir=_resolve_template_dir(out_dir.parent),
            built_at=built_at,
        )
        return res, (out_dir / "index.html").read_text(encoding="utf-8")

    @staticmethod
    @contextlib.contextmanager
    def _wide(newest: int):
        """Room for `newest` results in the paragraph and for two older ones in the shared row: the limits are lifted, nothing else."""
        from unittest import mock

        from scripts import build_dev_log

        with mock.patch.object(build_dev_log, "_TLDR_NEWEST", newest), mock.patch.object(
            build_dev_log, "_TLDR_CHARS", 10**6
        ), mock.patch.object(build_dev_log, "_OLDER_NAMED", 2), mock.patch.dict(build_dev_log.PAGE_CAPS, {"bytes": 10**6, "words": 10**6, "prose": 10**6}):
            yield

    @staticmethod
    @contextlib.contextmanager
    def _room_for_names():
        """Room for every name of the in-progress line, for tests of how its rows are sorted. The caps have tests of their own."""
        from unittest import mock

        from scripts import build_dev_log

        with mock.patch.dict(build_dev_log.PAGE_CAPS, {"prose": 600}):
            yield

    @staticmethod
    def _mutate(repo: pathlib.Path, rel: str, pairs: tuple[tuple[str, str], ...]) -> None:
        path = repo / rel
        text = path.read_text(encoding="utf-8")
        for old, new in pairs:
            assert old in text, f"Expected {old!r} in {rel}"
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")

    def test_newest_results_parsed_never_by_hand_and_said_in_plain_words(self) -> None:
        import ast
        import inspect
        from unittest import mock

        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
        expected_readings = {
            "MV-117": (
                self._MV117_REL,
                (
                    "clears_rd02_bar_cross_model",
                    "fast_matches_or_beats_slow",
                    "actionable_volume_after_section_rule",
                    "under_100ms_per_pair",
                    "0.9924",
                    "[0.9837, 0.9984]",
                    "0.9856",
                    "0.9724",
                    "+0.0131",
                    "1.6667",
                    "36.50",
                    "not a G-04 pass",
                ),
                ("523", "318", "60", "145", "5 MV-84 folds"),
            ),
            "MV-118": (
                self._MV118_REL,
                (
                    "fast_sec_clears_ablation_and_len_ctrl_bar",
                    "fast_sec_rescues_b1_to_actionable_bar",
                    "beats_mv103_and_cuts_mv114_b1",
                    "under_100ms_per_section",
                    "0.8146",
                    "[0.7092, 0.8908]",
                    "0.7965",
                    "0.8048",
                    "8.8333",
                    "[3.4156, 15.7500]",
                    "14.4583",
                    "0.8731",
                    "25.01",
                    "not a G-07 pass",
                ),
                ("250", "203", "74", "374", "5 MV-84 folds"),
            ),
            "MV-119": (
                self._MV119_REL,
                (
                    "no_gain_over_mv110_and_mv112",
                    "ctx40_neutral_or_worse_than_bare_top20",
                    "b2_slice_below_g07_2_bar",
                    "two_layer_ctx40_qwen38_oof",
                    "0.6773",
                    "[0.6167, 0.7476]",
                    "vs bar 0.80",
                    "MV-110 0.6863",
                    "MV-112 0.6930",
                    "+0.0073",
                    "[-0.0217, +0.0449]",
                    "0.7568",
                    "[0.6379, 0.8667]",
                    "negative result",
                    "not a G-07 pass",
                ),
                ("250", "74", "6,037", "5 MV-84 folds"),
            ),
            "MV-121": (
                self._MV121_REL,
                (
                    "no_gain_over_mv108_and_mv111",
                    "fast_nli_neutral_or_worse",
                    "nli_target_para_hit_below_80pct",
                    "under_250ms_per_candidate",
                    "two_layer_mv108_qwen2m_nli_oof",
                    "precision_at_r50 0.7834",
                    "recall_at_r50 0.5000",
                    "unperturbed_ff_per_doc_at_r50 1.4167",
                    ">= 0.70 / >= 0.50 / <= 1.0",
                    "-0.0209",
                    "[-0.0420, +0.0074]",
                    "78/207 = 0.3768",
                    "190.29",
                    "negative result",
                    "not a G-05 pass",
                ),
                ("5,208", "246", "4,962", "5 MV-84 folds"),
            ),
            "MV-120": (
                self._MV120_REL,
                (
                    "qwen_transfers_cross_family",
                    "lofo_matches_or_trails_qwen_only",
                    "corpus_ff_volume_too_high",
                    "content_controlled_cross_family",
                    "0.8530",
                    "[0.8179, 0.8851]",
                    "vs bar ≥ 0.75",
                    "+0.0002 [-0.0110, +0.0114]",
                    "modernbert_lofo_multifamily unperturbed_ff_per_doc_at_p050 150.3125",
                    "recall_at_5ff_per_doc 0.2128",
                    "bar ≤ 5.0 or bar ≥ 0.50",
                    "modernbert_qwen_only 122.6667, 0.2683",
                    "recall at 1 to 5 false flags per document is imprecise",
                    "not a G-06 pass",
                ),
                ("459", "6,037", "5 MV-84 folds"),
            ),
            "MV-122": (
                self._MV122_REL,
                (
                    "production_bundle_ready (isolated, trained_ok, calibration_improves, serve_ready)",
                    "all 6,037 labelled sentences",
                    "no public top-up",
                    "1,201 of 6,037 sentences read under the new definition",
                    "53 agreed positives, few of them read under the new definition (audit)",
                    "MV-84 kappa 0.4589 below the 0.60 bar",
                    "no generalisation estimate",
                    "the one-shot test_half evaluation is not run",
                    "not a gate result",
                ),
                ("6,037", "327"),
            ),
            "OOD-04": (
                self._OOD04_REL,
                (
                    "strong_ood_rd02_generalization, cut-off refit: transfer-only reading partial (audit);",
                    "fast_matches_or_beats_slow_ood",
                    "holds_across_stem_and_prose",
                    "actionable_ood_volume",
                    "deberta_nli_bidir_min, zero-shot score; cut-off refit",
                    "repetition ROC-AUC 0.9889 [0.9832, 0.9941] on 828 pooled pairs",
                    "prose recap 12 pairs from 2 of 10 Gutenberg documents",
                    "the ranking transfers",
                    "recap in prose is unmeasured",
                    "not a G-04 pass",
                ),
                ("828", "480 planted LLM paraphrases", "108 recap", "240 topical-overlap", "40 public OOD-01 docs", "0.00 USD"),
            ),
            "OOD-05": (
                self._OOD05_REL,
                (
                    "topup_gate_passed, no project gate; valid_run, role_topup_sufficient, rare_marks_masked",
                    "639 of 837 candidates kept",
                    "kappa between the two reads 0.7354",
                    "no mark label",
                    "225 labels and 4 of 8 heads without the sections that also hold OOD-01 evaluation sentences",
                    "agreement is stability, not correctness",
                    "no model trained in this run",
                    "not a gate pass",
                ),
                ("837 candidate sentences", "639 kept", "263 sections", "39 public documents", "2.85 USD"),
            ),
            "MV-125": (
                self._MV125_REL,
                (
                    "factcg_negatives_hold_in_published_format, not FactCG in general (audit);"
                    " control_passed_primary_call, templates_agree_on_every_axis",
                    "Recall@5 0.0687 -> 0.1210, chance 0.1133",
                    "+0.0077 [-0.0451, +0.0501], post hoc by the auditor",
                    "not a G-05 or G-07 pass",
                ),
                ("250 grounded claim paragraphs (MV-115)", "5,208 placement items (MV-121)", "24 disjoint non-MV-33 docs", "0.00 USD"),
            ),
            "OOD-06": (
                self._OOD06_REL,
                (
                    "cutoff_transfers, same paraphrasers, prose recap unmeasured;",
                    "at the private cut-off 5.5625",
                    "recall 459/480 paraphrases, specificity 100/108 recap and 233/240 topical-overlap pairs, each bar ≥ 0.80",
                    "prose recap 12 pairs from 2 documents",
                    "repetitions people write are not tested",
                    "not a G-04 pass",
                ),
                ("828", "40 public OOD-01 docs", "0.00 USD"),
            ),
            "MV-126": (
                self._MV126_REL,
                (
                    "topup_helps_public_without_private_harm, clean public sections only, fragile (audit); marks_harmed",
                    "role kappa +0.0357 [+0.0049, +0.0720] on 890 sentences in clean public sections, +0.0005 on all 2,171",
                    "private -0.0068 [-0.0138, +0.0015]",
                    "without one failed model +0.0318 [-0.0012, +0.0690], after the fact",
                    "comparative_or_contrastive -0.1220 [-0.1871, -0.0666]",
                    "holds for the present labels only",
                    "not a gate pass",
                ),
                ("890 agreed role sentences of 37 public documents", "4,102 private ones of 24", "0.00 USD"),
            ),
            "MV-128": (
                self._MV128_REL,
                (
                    "a candidate when it was read",
                    "kappa 0.6419 [0.5931, 0.6851], bar ≥ 0.60; 0.552 on the arXiv papers alone, below that bar",
                    "yes from Gemma 909, from Qwen 582",
                    "agreement is not correctness",
                ),
                ("2,614 sentences", "43 documents: 30 arXiv papers, 10 Gutenberg books, 3 private", "0.00 USD"),
            ),
            "MV-127": (
                self._MV127_REL,
                (
                    "wording M kept, not shown to agree better",
                    "kappa 0.628 against 0.627 for P, +0.002 [-0.016, +0.021]",
                    "round 1 +0.012 [-0.008, +0.031] on 2624 sentences",
                    "weak: provide_background_or_context 0.557, compare_or_contrast 0.586, accepted by the operator's ruling D-151",
                    "not a gate pass",
                ),
                ("2,612 sentences", "230 private sentences", "0.00 USD"),
            ),
            "MV-132": (
                self._MV132_REL,
                (
                    "decides nothing about the wording",
                    "C minus P +0.045 [-0.023, +0.112] on 185 sentences",
                    "on 40 disputed sentences both side with Qwen 20, with Gemma 8; 12 and 5 when the question changed",
                    "siding with a reader does not show that it is right",
                ),
                ("200 public sentences of 40 public documents", "6.810776 USD"),
            ),
            "MV-133": (
                self._MV133_REL,
                (
                    "decides nothing about the wording, M stays",
                    "repeat check 57 of 60 votes equal, bar 53; steady is not the same as right",
                    "M minus P +0.017 [-0.034, +0.068] on 199 sentences, not independent on the wording",
                    "on 40 disputed sentences with Qwen 24, with Gemma 10",
                    "Haiku not admitted",
                    "windows of two to four sentences not measured",
                    "no judge supported for a verdict on a single sentence",
                    "not a gate pass",
                ),
                ("200 public sentences of 40 public documents", "22.939747 USD"),
            ),
            "BM-02": (
                self._BM02_REL,
                (
                    "FactCG-DeBERTa-v3-Large ROC-AUC 0.8893 [0.8704, 0.9079], separates supported claims",
                    "mean average precision 0.0050 [-0.0211, 0.0315] against BGE-M3 cosine, no better than similarity",
                    "DeBERTa-v3-large NLI ROC-AUC 0.8785 [0.8578, 0.8981], separates supported claims",
                    "mean average precision -0.0067 [-0.0354, 0.0212] against BGE-M3 cosine, no better than similarity",
                    "bars 0.80 and 0.05",
                    "the NLI model did not see the end of 166 abstracts",
                    "nothing is shown about our own pairs",
                    "neither is offered again as evidence about support without a new reason",
                    "no flag, gate or threshold changed",
                ),
                ("1,109 claims, 1,259 pairs of a claim and a public abstract, 508 of them supported",),
            ),
            "BM-06": (
                self._BM06_REL,
                (
                    "Qwen3-Embedding-0.6B macro-F1 0.5622, -0.0172 [-0.0362, 0.0026], and P@5 0.4440, -0.0304 [-0.0408, -0.0204]",
                    "modernbert-embed-base macro-F1 0.5776, -0.0018 [-0.0203, 0.0159], and P@5 0.4443, -0.0301 [-0.0390, -0.0213]",
                    "each no better than BGE-M3 (0.5794 and 0.4744)",
                    "better needs 0.03 and an interval above 0, no better is under 0.01",
                    "for roles neither is shown to be worse",
                    "both leave the list of candidates unless a decision gives a new reason",
                    "nothing is shown about our own roles",
                    "no default, flag or gate changed",
                ),
                ("3,375 sentences in 521 public abstracts",),
            ),
            "BM-07": (
                self._BM07_REL,
                (
                    "the sentence before as a prefix macro-F1 0.5923, -0.0406 [-0.0581, -0.0234], no better than the sentence alone",
                    "P@5 0.4740, -0.0004 [-0.0110, 0.0101], no better than the sentence alone",
                    "late chunking macro-F1 0.6390, 0.0061 [-0.0111, 0.0245], no better than the sentence alone",
                    "P@5 0.5093, 0.0349 [0.0231, 0.0478], better than the sentence alone, but not at an equal place in the abstract (BM-09)",
                    "the sentence alone 0.6329 and 0.4744",
                    "better needs 0.03 and an interval above 0, no better is under 0.01",
                    "the prefix leaves the list of candidates unless a decision gives a new reason; late chunking stayed on it undecided until BM-09",
                    "nothing is shown about our own roles",
                    "no default, flag or gate changed",
                ),
                ("3,375 sentences in 521 public abstracts",),
            ),
            "BM-08": (
                self._BM08_REL,
                (
                    "whitening macro-F1 0.6166, -0.0163 [-0.0276, -0.0057], and P@5 0.4071, -0.0674 [-0.0777, -0.0571], no better than the plain vector on both",
                    "removing the top two directions macro-F1 0.6200, -0.0129 [-0.0229, -0.0028], and P@5 0.4543, -0.0201 [-0.0262, -0.0137], no better than the plain vector on both",
                    "the first 512 principal components macro-F1 0.6314, -0.0015 [-0.0098, 0.0066], and P@5 0.4731, -0.0014 [-0.0031, 0.0003], keeps the role on both",
                    "the first 256 principal components macro-F1 0.6483, 0.0154 [0.0038, 0.0271], and P@5 0.4681, -0.0063 [-0.0105, -0.0022], keeps the role on both",
                    "the first 128 principal components macro-F1 0.6446, 0.0117 [-0.0011, 0.0256], and P@5 0.4758, 0.0014 [-0.0048, 0.0074], keeps the role on both",
                    "the plain vector 0.6329 and 0.4744",
                    "better needs 0.03 and an interval above 0, no better is under 0.01",
                    "keeps the role means that a loss of 0.03 or more is ruled out, not that nothing is lost",
                    "a gain of a shorter vector has no reading and decides nothing",
                    "both transforms leave the list of candidates unless a decision gives a new reason",
                    "128 is named as a candidate for a smaller index",
                    "nothing is shown about our own roles",
                    "no default, flag or gate changed",
                ),
                ("3,375 sentences in 521 public abstracts",),
            ),
            "BM-09": (
                self._BM09_REL,
                (
                    "every example from the same fifth of its abstract",
                    "late chunking P@5 0.5397 against 0.5621 for the sentence alone, -0.0224 [-0.0310, -0.0132], no better at the same place",
                    "with examples from the whole pool it was above by 0.0349 (BM-07)",
                    "better needs 0.03 and an interval above 0, no better is under 0.01",
                    "late chunking leaves the list of candidates unless a decision gives a new reason",
                    "nothing is shown about our own roles",
                    "no default, flag or gate changed",
                ),
                ("3,375 sentences in 521 public abstracts",),
            ),
            "OOD-07": (
                self._OOD07_REL,
                (
                    "the cut-off holds, for Gemma’s paraphrases only",
                    "at the cut-off 5.5625 recall 0.9375, 225 of 240, bar ≥ 0.80; -0.01875 [-0.0500, 0.0125] against the stored Qwen ones",
                    "beside it, without a reading, Granite 0.9079, 217 of 239, -0.0481 [-0.0816, -0.0126], clearly lower",
                    "models wrote the paraphrases and no person judged a pair",
                    "repetition by real writers is not measured",
                    "not a G-04 pass",
                ),
                ("240 Gemma and 239 Granite paraphrases", "public OOD-01 docs", "0.00 USD"),
            ),
            "MV-134": (
                self._MV134_REL,
                (
                    "both labels measured in both parts",
                    "private: another agreed role on 45 of 3,736, role target changed on 1,061 of 6,037",
                    "yes from Gemma 0.3611, from Qwen 0.2570, 868 differ, half yes and half no in training, in no evaluation",
                    "public, apart: 6 of 2,051, 469 of 3,360",
                    "no person judged a label",
                    "agreement is not correctness",
                    "not a gate pass",
                ),
                ("6,037 private sentences of 24 documents", "apart, 3,360 public ones of 40", "0.00 USD"),
            ),
            "MV-136": (
                self._MV136_REL,
                (
                    "not added, dropped for good (D-165) by the rule fixed before the readings",
                    "kappa 0.4179 (bar 0.60)",
                    "21 of 84 agreed yes with the limitation role from neither reader, 0.2500 (bar 0.35)",
                    "0.0063 of all sentences (bar 0.01)",
                    "in 10 documents (bar 10, holds)",
                    "yes from Gemma 8.6%, from Qwen 2.7%",
                    "no person judged a sentence",
                    "not proof that writers do not state limitations",
                    "the scheme is unchanged",
                    "the idea goes on in another form, D-167, D-168",
                ),
                ("3,360 sentences of 40 public documents", "0.00 USD"),
            ),
            "MV-130": (
                self._MV130_REL,
                (
                    "they do not agree on given or not given",
                    "kappa 0.2261 on the section, 0.3763 on the paragraph (bar 0.60), lower ends 0.0839 and 0.2464 (bar 0.50)",
                    "no window is built",
                    "no person judged a claim",
                    "does not say that the claims lack grounds",
                    "not a gate pass",
                ),
                ("363 claims of 40 public documents", "0.00 USD"),
            ),
            "MV-137": (
                self._MV137_REL,
                (
                    "the first 128 in place of all 1,024 dimensions: keeps the role on both tasks",
                    "a loss of 0.03 or more is ruled out, not every loss",
                    "macro-F1 0.4830 against 0.4729, +0.0101 [-0.0161, 0.0381]",
                    "P@5 0.3927 against 0.3903, +0.0024 [-0.0028, 0.0078]",
                    "a candidate size for the exemplar index, none is built",
                    "labelled alike by two local models, checked by no person",
                    "not a G-03 pass",
                ),
                ("4,165 private sentences of 24 documents",),
            ),
            "OOD-08": (
                self._OOD08_REL,
                (
                    "no gain shown, which is not proof of no gain",
                    "balanced accuracy 0.9615 with the model asked near the cut-off, 0.9635 for the fast score alone, -0.0021 [-0.0146, 0.0115]",
                    "only 11 of the fast score's 28 errors lay where the model was asked",
                    "the fast score alone at 5.5625 is the candidate",
                    "machine-made labels, no person judged a pair",
                    "not a G-04 pass",
                ),
                ("720 pairs of 40 public documents", "0.00 USD"),
            ),
            "MV-138": (
                self._MV138_REL,
                (
                    "the promise does not carry over",
                    "E 0.1339 [0.1192, 0.1493]",
                    "tau 0.7302, T 1.7188",
                    "2 collapsed fold models (0.6402, 0.3772)",
                    "other 13 sit at 0.0703–0.0854",
                    "candidate for being shown only after the slow layer confirms it",
                    "no person judged a label",
                    "not a G-04 pass",
                ),
                ("2,283 agreed sentences of 40 public documents", "0.00 USD"),
            ),
            "MV-135": (
                self._MV135_REL,
                (
                    "15 fold models, 9 heads",
                    "role no clear difference (-0.0000 private, +0.0020 public)",
                    "seven kept marks uncertain (no harm shown)",
                    "states_own_conclusion usable (0.8162 private, 0.8339 public)",
                    "2 of 17 models collapsed on unseen text while passing training-text checks",
                    "production serve bundle ready (9/9 heads shown, role_accept_tau 0.7302, nested error_accepted 10.32%)",
                    "step 3 itself had no unseen-text estimate (checked on public text in MV-141 / D-171)",
                    "no person judged a sentence",
                    "not a gate pass",
                ),
                ("4,165 private agreed roles in 24 documents", "2,283 public in 40", "0.00 USD"),
            ),
            "MV-141": (
                self._MV141_REL,
                (
                    "no_collapse_detected",
                    "40 public OOD-01 documents (3,360 sentences, 2,283 agreed roles, unseen in training)",
                    "role_kappa 0.7233 [0.6974, 0.7482]",
                    "states_own_conclusion F1 0.8817 [0.8493, 0.9067]",
                    "all 8 mark heads F1 0.8077–0.9263",
                    "E 0.0781 [0.0619, 0.0952]",
                    "tau 0.7302, T 1.7188",
                    "clears the MV-135 production serve bundle for rebuilding MV-123 step 1 freeze",
                    "test_half remains closed without operator authorization",
                    "public text only, no person judged a sentence",
                    "not a gate pass",
                ),
                ("2,283 agreed public roles in 3,360 sentences of 40 public documents", "0.00 USD"),
            ),
            "MV-131": (
                self._MV131_REL,
                (
                    "judge_not_admitted",
                    "D-175",
                    "terminal one-attempt rule",
                    "closes MV-131",
                    "claude-sonnet-5-5",
                    "JSON-only system prompt",
                    "single-block JSON extraction",
                    "attempts=2",
                    "3-read majority vote",
                    "228/228 calls ok on attempt 1",
                    "$0.26 USD",
                    "$23.43 / $100.00",
                    "16/16",
                    "29/30 (96.7%)",
                    "28/29 (96.6%)",
                    "synthetic_below_0.85",
                    "13/16 (81.25%)",
                    "0/207",
                    "c2.gemma-26b",
                    "c0.qwen3.8-27b-hq",
                    "4/4",
                    "forced_finds_safe: true",
                    "8/135 (5.9%)",
                    "4/135 (3.0%)",
                    "zero GPU re-runs",
                    "40 public OOD-01 documents",
                    "public text only, no person judged a sentence or paragraph",
                    "not a gate pass",
                    "test_half untouched",
                ),
                ("40 public OOD-01 documents", "0.26 USD"),
            ),
            "MV-142": (
                self._MV142_REL,
                (
                    "placement_holds_and_transfers",
                    "student_preserves_structure",
                    "stickiness_or_position_only",
                    "MV-141-cleared MV-135",
                    "24 private discovery docs, 191 sections",
                    "home_pair_acc 0.6273 [0.5916, 0.6582]",
                    "intruder_auc 0.6036 [0.5610, 0.6401]",
                    "40 public docs, 181 sections",
                    "home_pair_acc 0.6102 [0.5760, 0.6406]",
                    "intruder_auc 0.6367 [0.5862, 0.6875]",
                    "all lower 95% CIs > 0.55",
                    "transition r 0.9571 (Discovery) / 0.9407 (Public OOD-01)",
                    "positional r 0.9894 / 0.9542",
                    "Δ_nonself +0.0366 [+0.0014, +0.0685]",
                    "+0.0636 [+0.0294, +0.0996]",
                    "within-paragraph transitions",
                    "Δ_pos 95% CIs cross zero on both splits",
                    "pure CPU ($0.00 USD)",
                    "strictly LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half untouched",
                ),
                ("24 private discovery docs (191 eligible sections) and 40 public OOD-01 docs (181 eligible sections", "0.00 USD"),
            ),
            "MV-143": (
                self._MV143_REL,
                (
                    "no_clear_mark_gain",
                    "no_gain_over_bge",
                    "bge_holds_and_transfers",
                    "24 private discovery docs, 191 sections",
                    "40 public OOD-01 docs, 181 sections",
                    "8 frozen D-161 mark heads",
                    "all paired 95% CIs cross zero",
                    "+0.0055 [-0.0008, +0.0125]",
                    "0.0008",
                    "+0.0311 [+0.0166, +0.0450]",
                    "0.7715",
                    "0.7433",
                    "0.5883",
                    "0.6724",
                    "0.8288",
                    "0.7580",
                    "0.7007",
                    "0.7063",
                    "pure CPU ($0.00 USD)",
                    "strictly LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half untouched",
                ),
                ("24 private discovery docs (191 eligible sections) and 40 public OOD-01 docs (181 eligible sections", "0.00 USD"),
            ),
            "MV-144": (
                self._MV144_REL,
                (
                    "centering_improves_placement",
                    "pca128_inconclusive",
                    "partial_hybrid_gain",
                    "24 private discovery docs, 191 sections",
                    "40 public OOD-01 docs, 181 sections",
                    "+0.0573 [+0.0449, +0.0699]",
                    "+0.0109 [-0.0098, +0.0409]",
                    "+0.1124 [+0.0880, +0.1338]",
                    "+0.0468 [+0.0126, +0.0845]",
                    "-0.0161",
                    "-0.0115",
                    "0.8247",
                    "0.6980",
                    "+0.0093 [+0.0015, +0.0251]",
                    "pure CPU ($0.00 USD)",
                    "strictly LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half untouched",
                ),
                ("24 private discovery docs (191 eligible sections) and 40 public OOD-01 docs (181 eligible sections", "0.00 USD"),
            ),
            "MV-145": (
                self._MV145_REL,
                (
                    "centering_improves_flagging",
                    "fast_oof_improves_flagging",
                    "fast_insufficient_for_funnel",
                    "24 private discovery docs, 191 pos + 2,966 neg",
                    "40 public OOD-01 docs, 181 pos + 1,476 neg",
                    "+0.0821 [+0.0593, +0.1151]",
                    "+0.0524 [+0.0213, +0.0976]",
                    "+0.1356 [+0.0982, +0.1819]",
                    "+0.2320 [+0.1720, +0.2862]",
                    "+0.0513 [+0.0005, +0.0931]",
                    "+0.1204 [+0.0667, +0.1746]",
                    "+0.1001 [+0.0506, +0.1495]",
                    "+0.0442 [-0.0111, +0.1105]",
                    "0.2535",
                    "0.3745",
                    "11.04",
                    "3.68",
                    "0.6492",
                    "0.5869",
                    "0.5525",
                    "0.4581 below 0.70",
                    "pure CPU ($0.00 USD)",
                    "strictly LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half untouched",
                ),
                ("24 private discovery docs (191 pos + 2,966 neg) and 40 public OOD-01 docs (181 pos + 1,476 neg", "0.00 USD"),
            ),
            "MV-146": (
                self._MV146_REL,
                (
                    "neither_reader_valid",
                    "not_measured",
                    "40 public OOD-01 docs",
                    "181 perturbed + 181 clean",
                    "408 calls/reader",
                    "c0.qwen3.8-27b-hq",
                    "c2.gemma-26b",
                    "4/5 bars",
                    "11/16 = 0.6875",
                    "13/16 = 0.8125",
                    "TP=27 / FP=0",
                    "P_op 1.0000",
                    "R_exact 0.1492 [0.0924, 0.2065]",
                    "FF_clean 0.0000",
                    "TP=29 / FP_clean=31 / FP_wrong=31",
                    "P_op 0.3187",
                    "R_exact 0.1602 [0.1092, 0.2197]",
                    "FF_clean 0.7750",
                    "TP=16 / FP=0",
                    "R_exact 0.0884",
                    "$0.00 USD",
                    "strictly LLM-built and provisional",
                    "Public OOD-01 only",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half & discovery untouched",
                ),
                ("40 public OOD-01 docs (181 perturbed + 181 clean sections, 408 calls/reader", "0.00 USD"),
            ),
            "MV-147": (
                self._MV147_REL,
                (
                    "both_verifiers_valid",
                    "two_layer_insufficient_for_g05",
                    "40 public OOD-01 docs",
                    "181 perturbed + 181 clean",
                    "724 top-2 fast candidates",
                    "770 calls/reader",
                    "c0.qwen3.8-27b-hq",
                    "c2.gemma-26b",
                    "5/5 bars",
                    "100%",
                    "P_op 0.8077 [0.7000, 0.9216]",
                    "FF_clean/doc 0.0750 [0.0000, 0.1750]",
                    "R_exact 0.2320 [0.1667, 0.2971]",
                    "TP=42, FP_clean=3, FP_wrong=7",
                    "gemma_top2 P_op 0.5063",
                    "R_exact 0.2210",
                    "FF_clean/doc 0.4750",
                    "consensus_top2 P_op 0.8857",
                    "R_exact 0.1713",
                    "FF_clean/doc 0.0500",
                    "top1 0.4033",
                    "top2 0.5470",
                    "43/99 = 0.4343",
                    "40/99 = 0.4040",
                    "$0.00 USD",
                    "zero retraining",
                    "strictly LLM-built and provisional",
                    "Public OOD-01 only",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half & discovery untouched",
                ),
                ("40 public OOD-01 docs (181 perturbed + 181 clean sections, 770 calls/reader", "0.00 USD"),
            ),
            "MV-148": (
                self._MV148_REL,
                (
                    "partial_local_coherence_gain",
                    "proposer_still_insufficient",
                    "24 private discovery docs",
                    "191 sections",
                    "40 public OOD-01 docs",
                    "181 perturbed sections",
                    "Δ_pr_auc +0.0767 [+0.0353, +0.1180]",
                    "0.2072 -> 0.2839",
                    "Δ_pr_auc -0.0119 [-0.0583, +0.0340]",
                    "0.3228 -> 0.3109",
                    "Δ_top2_recall_ceiling +0.0110 [-0.0351, +0.0578]",
                    "95/181 -> 97/181 = 53.59%",
                    "P@R50 0.2103",
                    "0.3463",
                    "FF/doc@R50 13.4583",
                    "3.3500",
                    "0.4521 < 0.70",
                    "125/181 = 0.6906 [0.6175, 0.7571]",
                    "147/181 = 0.8122 [0.7421, 0.8785]",
                    "pure CPU ($0.00 USD)",
                    "zero retraining",
                    "strictly LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half untouched",
                ),
                ("24 private discovery docs (191 sections) and 40 public OOD-01 docs (181 perturbed sections", "0.00 USD"),
            ),
            "MV-139": (
                self._MV139_REL,
                (
                    "MV-140 closes without a run",
                    "28/30",
                    "11 yes",
                    "17 no",
                    "2 not sure",
                    "0 notes",
                    "criticism of other people's work: no",
                    "10/11 = 0.9091",
                    "Gemma 8/17 = 0.4706",
                    "Qwen 9/17 = 0.5294",
                    ">= 13/17",
                    "state_limitation_or_caveat",
                    "one person, a chosen sample",
                    "$0.00 USD",
                ),
                ("30 public sentences (28 answered yes/no; one person, a chosen sample", "0.00 USD"),
            ),
            "MV-149": (
                self._MV149_REL,
                (
                    "both_verifiers_valid",
                    "graded_two_layer_insufficient_for_g05",
                    "40 public OOD-01 docs",
                    "181 perturbed + 181 clean sections",
                    "1,494 calls/reader",
                    "5/5",
                    "qwen_top4_argmax_fixed_ge6",
                    "R_exact 0.2762 [0.2043, 0.3543]",
                    "P_op 0.8065 [0.6956, 0.9104]",
                    "FF_clean/doc 0.0750 [0.0000, 0.1500]",
                    "PR-AUC 0.6149",
                    "ROC-AUC 0.7891",
                    "Δ_R_exact vs MV-147 +0.0442 [-0.0166, 0.1029]",
                    "gemma_top4_argmax_fixed_ge6",
                    "0.3591",
                    "0.3963",
                    "1.2750",
                    "mean_top4_argmax_tau_oof",
                    "0.6371",
                    "0.8099",
                    "0.7966",
                    "0.2597",
                    "90 true intruders at 0",
                    "147/181 = 81.22%",
                    "MV-150 / D-184",
                    "$0.00 USD",
                    "zero retraining",
                    "strictly LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half & discovery untouched",
                ),
                ("40 public OOD-01 docs (181 perturbed + 181 clean sections, 1,494 calls/reader", "0.00 USD"),
            ),
            "MV-150": (
                self._MV150_REL,
                (
                    "neither_verifier_valid",
                    "not_measured",
                    "40 public OOD-01 docs",
                    "181 perturbed + 181 clean sections",
                    "408 calls/reader",
                    "4/5",
                    "347/362 = 0.9586",
                    "328/362 = 0.9061",
                    "qwen_listwise_top4",
                    "R_exact 0.1934 [0.1402, 0.2515]",
                    "P_op 0.8537",
                    "FF_clean/doc 0.0250",
                    "Δ_R_exact vs MV-149 -0.0829 [-0.1374, -0.0312]",
                    "gemma_listwise_top4",
                    "0.2928",
                    "0.4862",
                    "0.8250",
                    "consensus_listwise_top4",
                    "0.1602",
                    "0.9355",
                    "closes zero-shot 26B–27B local-LLM verifier line on Public OOD-01 per D-184",
                    "MV-151 / D-185",
                    "$0.00 USD",
                    "zero retraining",
                    "strictly LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half & discovery untouched",
                ),
                ("40 public OOD-01 docs (181 perturbed + 181 clean sections, 408 calls/reader", "0.00 USD"),
            ),
            "MV-151": (
                self._MV151_REL,
                (
                    "xenc_insufficient_for_g05",
                    "24 Discovery docs (5-fold CV)",
                    "40 public OOD-01 docs",
                    "181 perturbed + 181 clean sections",
                    "5,868 sentences/arm",
                    "offline ModernBERT-large",
                    "zero LLM calls",
                    "$0.00 USD",
                    "tau_oof = 1.0",
                    "oof_tp = 1",
                    "oof_fp_clean = 1",
                    "PR-AUC 0.1765",
                    "ROC-AUC 0.7497",
                    "flagged 0 sentences",
                    "R_exact 0.0000",
                    "P_op null",
                    "Δ_R_exact -0.2762 [-0.3524, -0.2043] vs MV-149",
                    "Δ_PR_AUC -0.0263 [-0.1069, 0.0535] vs MV-148 on 1,657 Part B subset",
                    "PR-AUC 0.1052",
                    "ROC-AUC 0.7504",
                    "11.5×–57.3× faster than MV-149",
                    "MV-152 (D-186)",
                    "MV-153",
                    "G-05",
                    "strictly self-supervised / LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half & MV-33 untouched",
                ),
                ("24 Discovery docs (5-fold) -> 40 public OOD-01 docs (181 perturbed + 181 clean sections, 5,868 sentences/arm", "0.00 USD"),
            ),
            "MV-152": (
                self._MV152_REL,
                (
                    "comp_xenc_insufficient_close_synthetic_placement",
                    "24 Discovery docs (5-fold CV)",
                    "40 public OOD-01 docs",
                    "181 perturbed + 181 clean sections",
                    "724 + 724 pinned top-4 candidates",
                    "D-161-initialized ModernBERT-large",
                    "zero LLM calls",
                    "$0.00 USD",
                    "tau_oof = 2.96875",
                    "oof_r_exact = 0.1204",
                    "oof_p_op = 0.4107",
                    "PR-AUC 0.3614",
                    "ROC-AUC 0.7248",
                    "C = 0.1",
                    "tau_oof = 0.5568",
                    "oof_tp = 1",
                    "oof_r_exact = 0.0052",
                    "oof_p_op = 1.0000",
                    "PR-AUC 0.4198",
                    "ROC-AUC 0.7565",
                    "flagged 20 sections",
                    "TP = 5",
                    "FP_clean = 7",
                    "FP_wrong = 8",
                    "R_exact 0.0276",
                    "P_op 0.2500",
                    "FF_clean/doc 0.1750",
                    "Δ_R_exact -0.2486 [-0.3220, -0.1768] vs MV-149",
                    "PR-AUC 0.3482",
                    "ROC-AUC 0.6975",
                    "hybrid flagged 0",
                    "R_exact 0.0000",
                    "P_op null",
                    "Δ_R_exact -0.2762 [-0.3523, -0.2047] vs MV-149",
                    "Δ_PR_AUC +0.0339 [0.0007, 0.0745] vs MV-148",
                    "PR-AUC 0.4069",
                    "ROC-AUC 0.7582",
                    "468 ms/doc",
                    "2,340 ms/doc",
                    "46.1× faster than MV-149",
                    "synthetic single-sentence placement iteration is now closed per D-186",
                    "MV-153 (D-187)",
                    "G-05 Gate-Readiness Brief",
                    "strictly self-supervised / LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half & MV-33 untouched",
                ),
                ("24 Discovery docs (5-fold) -> 40 public OOD-01 docs (181 perturbed + 181 clean sections, 724 + 724 pinned top-4 candidates", "0.00 USD"),
            ),
            "MV-153": (
                self._MV153_REL,
                (
                    "missing_move_insufficient_for_g05",
                    "d161_moves_add_beyond_topic",
                    "24 Discovery docs (295 eligible sections)",
                    "40 public OOD-01 docs (249 eligible sections, 1,120 pos / 872 neg",
                    "pure CPU",
                    "zero LLM calls",
                    "$0.00 USD",
                    "d161_move_cooc P_op 0.9000",
                    "R_op 0.1366",
                    "FF_clean/doc 0.4250",
                    "d161_move_plus_marks P_op 0.8966",
                    "R_op 0.1393",
                    "FF_clean/doc 0.4500",
                    "hybrid_oof P_op 0.8929",
                    "R_op 0.1339",
                    "FF/doc@R50 1.7000–3.1750",
                    "Δ_presence_macro_auc +0.1240 [+0.0806, +0.1682]",
                    "+0.1147 [+0.0758, +0.1542]",
                    "marks +0.0257",
                    "G-05 Gate-Readiness Brief",
                    "MV-154 (D-188/D-189)",
                    "strictly LLM-built and provisional",
                    "no person judged a sentence",
                    "not a G-05 pass",
                    "unwired by design",
                    "test_half & MV-33 untouched",
                ),
                ("24 Discovery docs (295 eligible sections) -> 40 public OOD-01 docs (249 eligible sections, 1,120 pos / 872 neg; pure CPU, 0.00 USD",),
            ),
            "MV-154": (
                self._MV154_REL,
                (
                    "definition_below_agreement_bar",
                    "trigger_operator_page = false",
                    "40 disjoint held-out Public OOD-01 docs",
                    "3,360 sentences",
                    "30 arXiv 2,520 + 10 Gutenberg 840",
                    "$0.00 USD",
                    "c2.gemma-26b",
                    "c0.qwen3.8-27b-hq",
                    "24/24",
                    "6/6 external_work_polemic",
                    "validity measured (0 repairs)",
                    "0.3819 -> 0.5280",
                    "+0.1462 [+0.0713, +0.2216]",
                    "arxiv 0.4295 -> 0.5335",
                    "gutenberg 0.1940 -> 0.3761",
                    "mean_yes_rate 0.0521",
                    "yes_rate_ratio 2.3654",
                    "Gemma 246 vs Qwen 104",
                    "beside 21/96 = 0.2188",
                    "beside_of_all 0.0063",
                    "beside_docs 15",
                    "closed terminally per D-189",
                    "G-05 Gate-Readiness Brief ([A→H])",
                    "MV-123 test_half",
                    "strictly LLM-built and provisional",
                    "no person judged a held-out sentence",
                    "unwired by design",
                    "no flag/gate/default changed",
                    "test_half (29 docs) & MV-33 (7 docs) untouched",
                ),
                ("40 disjoint held-out Public OOD-01 docs (3,360 sentences: 30 arXiv 2,520 + 10 Gutenberg 840; local 3090 readers, 0.00 USD",),
            ),
            "MV-123": (
                self._MV123_REL,
                (
                    "ood_teachers_reliable",
                    "strong_ood_generalization",
                    "all_7_passing_marks_generalize",
                    "read_sentences_score_higher = false",
                    "29 locked private test_half docs",
                    "603 sections",
                    "2,074 planned sentences",
                    "97.35% dual-reader coverage",
                    "$0.00 USD",
                    "reader_role_kappa 0.6082 [0.5615, 0.6534]",
                    "outside_rate 0.0359",
                    "role_kappa 0.7460 [0.7008, 0.7888]",
                    "error 0.2107 [0.1740, 0.2498]",
                    "tau 0.7302",
                    "T 1.7188",
                    "coverage 0.5408 [0.4970, 0.5869]",
                    "error_accepted 0.0645 [0.0434, 0.0900]",
                    "0.7738–0.9212",
                    "states_own_conclusion 0.7953",
                    "0.0988 @ 0.50",
                    "0.1005 @ 0.450",
                    "-0.0690 [-0.1321, +0.0000]",
                    "+0.0066 [-0.0738, 0.0974]",
                    "unread_verdicts (n = 677, no summary reads)",
                    "G-01/G-04 Gate-Readiness Brief (docs/discovery/g01-g04-gate-readiness-brief-r313.md, [A→H])",
                    "strictly LLM-built and provisional",
                    "no expert or operator judged a label",
                    "not a gate pass",
                    "unwired by design",
                    "no flag/gate/default changed",
                    "test_half partially read by MV-42/MV-63",
                ),
                ("29 locked private test_half docs (603 sections, 2,074 planned sentences, 97.35% dual-reader coverage; local 3090 readers, 0.00 USD",),
            ),
        }
        for item, (rel, reading_toks, pop_toks) in expected_readings.items():
            with self.subTest(reading=item):
                self.assertIn(item, readings, f"Missing audited reading entry: {item}")
                parsed = readings[item]
                self.assertEqual(parsed["source"], rel)
                self.assertEqual(parsed["status_label"], "Provisional")
                for tok in (*reading_toks, "D-023 audited"):
                    self.assertIn(tok, parsed["reading"], f"Missing {item} metric {tok!r}")
                # A result on other documents names them; the rest ran on the private discovery documents.
                docs_tok = () if "docs_said" in parsed else ("24 disjoint non-MV-33 docs", "0.00 USD")
                for tok in (*pop_toks, *docs_tok):
                    self.assertIn(tok, parsed["population"], f"Missing {item} population token {tok!r}")
                # The BM rows are the results whose labels people made: annotators outside this project.
                made = {
                    "BM-02": "Labels by SciFact's annotators, people outside this project",
                    "BM-06": "Labels by the crowd annotators of CSAbstruct, people outside this project",
                    "BM-07": "Labels by the crowd annotators of CSAbstruct, people outside this project",
                    "BM-08": "Labels by the crowd annotators of CSAbstruct, people outside this project",
                    "BM-09": "Labels by the crowd annotators of CSAbstruct, people outside this project",
                    "MV-139": "Operator answers on a chosen public sample",
                }.get(item, "LLM-built")
                self.assertTrue(parsed["basis"].startswith(made), parsed["basis"])
                self.assertIn("no expert judgment", parsed["basis"])

        # Never by hand. The builder holds none of the newest records' figures as a literal, and a
        # verdict only once, in the vocabulary of its axis (`1.6667`,
        # `14.4583`, `0.6863`, `0.6930`, `5,208`, `6,037`, `1,201`, `0.4589`, `0.9941` and `0.0687`
        # are fallbacks of older rows' code and are left out of this list).
        builder_src = BUILDER_SRC.read_text(encoding="utf-8")
        for literal in (
            "0.9924",
            "0.9837",
            "0.9856",
            "0.9724",
            "0.0131",
            "36.4975",
            "36.50",
            "0.8146",
            "0.7965",
            "0.8048",
            "8.8333",
            "8.83",
            "0.8731",
            "25.01",
            "0.6773",
            "0.6167",
            "0.7568",
            "0.7834",
            "1.4167",
            "0.3768",
            "190.29",
            "0.8530",
            "0.8179",
            "0.8851",
            "0.8506",
            "0.8554",
            "150.3125",
            "150.31",
            "122.6667",
            "0.2128",
            "0.2683",
            "0.988931",
            "0.9889",
            "0.983241",
            "0.9832",
            "0.994060",
            "0.9563",
            "0.9259",
            "0.9708",
            "5.5625",
            "0.1210",
            "0.1133",
            "0.0077",
            "0.7354",
            "639",
            "837",
            "0.0049",
            "0.0318",
            "0.1220",
            "0.6419",
            "0.5931",
            "909",
            "582",
            "0.628",
            "0.627",
            "0.557",
            "2,612",
            "2612",
            "+0.045",
            "+0.017",
            "22.94",
            "0.8893",
            "0.8785",
            "0.0050",
            "1,259",
            "0.0172",
            "0.0304",
            "0.0406",
            "0.0349",
            "0.5794",
            "0.6329",
            "0.4744",
            "3,375",
            "0.0163",
            "0.0129",
            "0.0674",
            "0.0201",
            "0.6446",
            "0.6483",
            "0.5397",
            "0.5621",
            "0.0224",
            "0.0310",
            "0.0132",
            "0.9375",
            "0.938",
            "0.01875",
            "0.9079",
            "0.908",
            "0.0481",
            "0.0816",
            "0.0126",
            "3,736",
            "3736",
            "3691",
            "1,061",
            "1061",
            "0.3611",
            "0.2570",
            "36%",
            "26%",
            "868",
            "0.4179",
            "0.418",
            "0.0858",
            "0.0274",
            "0.0063",
            "8.6%",
            "2.7%",
            "0.2261",
            "0.3763",
            "0.0839",
            "0.2464",
            "0.0101",
            "0.0161",
            "0.0381",
            "4,165",
            "1,024",
            "0.9615",
            "0.9635",
            "0.962",
            "0.964",
            "0.0021",
            "0.0146",
            "0.0115",
            "0.1339",
            "0.1192",
            "0.1493",
            "0.7302",
            "1.7188",
            "0.6402",
            "0.3772",
            "0.0703",
            "0.0854",
            "0.8162",
            "0.8339",
            "10.32%",
            "0.1032",
            "2,283",
            "0.7233",
            "0.6974",
            "0.7482",
            "0.8817",
            "0.8493",
            "0.9067",
            "0.8077",
            "0.9263",
            "0.0781",
            "0.0619",
            "0.0952",
            "2,082",
            "0.7100",
            "0.7617",
            "0.6935",
            "0.8790",
            "0.9643",
            "0.8273",
            "0.6906",
            "0.7130",
            "0.6627",
            "0.2412",
        ):
            self.assertNotIn(literal, builder_src, f"Value {literal!r} of a newest record is typed into the builder")
        vocabulary = [
            verdict
            for entry in build_dev_log._READING_CATALOG
            for key in entry
            if key.endswith("_reached")
            for verdict in (*entry[key].split(), *entry[key[: -len("reached")] + "below"].split())
        ]
        self.assertEqual(len(vocabulary), 30)
        # The labels of the other axes stand once as well, in `_VERDICT_SETS`. Four of them are
        # also fallbacks of older rows' code and are left out.
        in_sets = [label for known in build_dev_log._VERDICT_SETS.values() for label in known.split()]
        # One label stands in two sets: an invalid run gives it to both label axes of OOD-05 (finding 5
        # of the review of PR #1664). It is written once, as a name.
        self.assertEqual(sorted(x for x in set(in_sets) if in_sets.count(x) > 1), ["blocked_by_invalid_run"])
        for axis in ("role_topup_verdict", "mark_topup_verdict"):
            self.assertIn("blocked_by_invalid_run", build_dev_log._VERDICT_SETS[axis].split())
        self.assertEqual(len(in_sets), len(set(in_sets)) + 1)
        self.assertEqual(set(in_sets) & set(vocabulary), set())
        vocabulary += sorted(set(in_sets) - {"under_100ms_per_section", "b2_slice_below_g07_2_bar", "invalid_run", "blocked_by_invalid_run"})
        # Finding 4 of the review of PR #1650: no figure is typed beside a parsed one. Where an
        # audit's count stands in no tracked record, the sentence does without the count. What is
        # typed from an audit is its limit in plain words, without a digit, in the catalog.
        self.assertEqual([e["item"] for e in build_dev_log._READING_CATALOG if any(k.startswith("audit_") for k in e)], [])
        limits = {e["item"]: e["limit"] for e in build_dev_log._READING_CATALOG if "limit" in e}
        self.assertEqual(sorted(limits), ["BM-02", "BM-06", "BM-07", "BM-08", "BM-09", "D-191", "D-193", "D-194", "D-198", "D-199", "D-203", "D-208", "D-210", "IR-04", "LY-08", "MV-120", "MV-122", "MV-123", "MV-125", "MV-126", "MV-127", "MV-128", "MV-130", "MV-131", "MV-132", "MV-133", "MV-134", "MV-135", "MV-136", "MV-137", "MV-138", "MV-139", "MV-141", "MV-142", "MV-143", "MV-144", "MV-145", "MV-146", "MV-147", "MV-148", "MV-149", "MV-150", "MV-151", "MV-152", "MV-153", "MV-154", "OOD-04", "OOD-05", "OOD-06", "OOD-07", "OOD-08", "VF-09"])
        for item, limit in limits.items():
            self.assertIsNone(re.search(r"\d", limit), f"{item}: a figure is typed into the limit {limit!r}")
        for verdict in vocabulary:
            self.assertEqual(
                len(re.findall(rf"(?<![a-z0-9_]){verdict}(?![a-z0-9_])", builder_src)),
                1,
                f"Verdict {verdict!r} must appear once, in the vocabulary of its axis, and nowhere as a typed value",
            )
        self.assertNotIn("n/a", builder_src)

        # Zero unused locals in render_html.
        fn_node = ast.parse(inspect.getsource(build_dev_log.render_html)).body[0]
        assert isinstance(fn_node, ast.FunctionDef)
        assigned: set[str] = set()
        loaded: set[str] = set()
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Name):
                (assigned if isinstance(node.ctx, ast.Store) else loaded).add(node.id)
        unused_locals = sorted(name for name in (assigned - loaded) if not name.startswith("_"))
        self.assertEqual(unused_locals, [], f"Unused locals in render_html: {unused_locals}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            _res, html_text = self._build(DOCS, tmp_path / "out")
            build_dev_log.check_privacy(html_text)

            # 1) The TL;DR says in plain words what the newest results show, newest first: what was
            #    tested, the figure with its basis, the limit its audit named, and whether the bar
            #    was reached. MV-122 is a checkpoint and is said as one. The OOD rows name their own
            #    documents, so the count the others share is said "unless said".
            #    What no person has checked stands beside the frozen scheme, so the head does not repeat it.
            head = " (provisional; no gate pass)."
            head_wide = " (provisional, 24 documents unless said; G-03, G-04 passed; 0/6 live signal flags (I6))."
            fx_done_cnt = sum(
                len(re.findall(r"^- \[[xX]\] ", p.read_text(encoding="utf-8"), re.M))
                for p in sorted((DOCS / "docs").glob("todo-0*.md"))
            )
            fx_open_cnt = sum(
                len(re.findall(r"^- \[ \] ", p.read_text(encoding="utf-8"), re.M))
                for p in sorted((DOCS / "docs").glob("todo-0*.md"))
            )
            fx_ratio_str = f"{fx_done_cnt}/{fx_done_cnt + fx_open_cnt}"
            vf09 = (
                " Stage-1 proposals, live local-LLM bridge & service hardening through VF-09 (VF-09):"
                " D-210 Stage-1 proposal workflow wired behind default-OFF --enable-proposals (I6):"
                " UX-01–UX-03 diff-first panel, VF-07 6-axis verification panel (2 ok, 4 unavailable, VF-11),"
                " and EL-02 provenance & manual-edit capture pass 4/4 Chromium"
                " (1440x900 & 390x844 light/dark, 0 doc steps I5, 0 errors, 0 px overflow);"
                " GE-03/GE-04 stdlib local-LLM proposal bridge verified live on gemma-26b-gguf 2/2 Chromium"
                " (1440x900 light/dark, local-llm mode, 64-hex run id);"
                " VF-08/VF-09 multi-candidate switcher, hidden-candidate counter/toggle & non-directive ordering note wired in editor UI;"
                " service hardening adds LY-09/LY-11 handler forget-sections, SV-02/CA-01 batched LMDB & evictions,"
                " and DS-01 label-store locking & 0o600/O_NOFOLLOW;"
                f" active docs/todo-0*.md now {fx_ratio_str}"
                " (LLM-built / synthetic browser verification (provisional),"
                " 0 expert, $0.00 USD, offline I9, not a G-02/G-08 gate verdict);"
                " proposals opt-in default-OFF (--enable-proposals, I6), G-02/G-08 pending."
            )
            ir04 = (
                " Stage-1 Workbench through IR-04 & LY-04–LY-11 (IR-04):"
                " D-210 Stage-1 Workbench closes +10 rows since LY-08"
                " (RD-03 SuppressionStore un-marking UI 4/4 Chromium,"
                " LY-04–LY-07 live provisional-to-slow-layer polling 4/4 Chromium with 0 doc steps I5 & 0 px shift RE-07,"
                " CE-03 12/12 gate statuses with G-03/G-04 in debug panel 4/4 Chromium,"
                " LY-10/LY-11 live LayerReconciler E2E & section cleanup,"
                " LY-09 frontend deleted-section proxy wiring 4/4 Chromium,"
                " and IR-04 live-HTTP 100k-word keystroke benchmark on RTX 3090 bf16:"
                " p50 61.50 ms / p95 74.23 ms / max 84.39 ms < 100 ms PASS);"
                f" active docs/todo-0*.md now {fx_ratio_str}"
                " (1440x900 & 390x844 light/dark, 0 errors, 0 px overflow, 0 external requests, I3/I5/I8/I9 clean;"
                " LLM-built / synthetic 100k-word scale verification (provisional),"
                " 0 expert, $0.00 USD, offline I9, not a gate verdict);"
                " D-192/opt-in flags off, G-01 move off (I6)."
            )
            ly08 = (
                " Stage-1 Workbench wave through LY-08 & UX-05 (LY-08):"
                " D-210 Stage-1 Workbench wave closes +14 wired, Chromium-verified rows"
                " (AP-02 document I/O, IA-05 edit-log live wiring, IN-05 distillation bridge,"
                " LG-03–LG-05 CVD-safe light/dark palettes, BH-05 X-Doc-Dir image paste/drop,"
                " RE-03 section margin-ribbon markers, OV-02 section comparison strip,"
                " IN-02–IN-04 sequence/support/register inspector, UX-05 local acceptance statistics,"
                f" and LY-08 live debug panel & DisagreementMonitor); active docs/todo-0*.md now {fx_ratio_str};"
                " tracked Chromium checks pass for LY-08 (4/4, 2 disagreement rows)"
                " & UX-05 (4/4, 5 stats / 2 genres) across 1440x900 & 390x844"
                " (light/dark, 0 errors, 0 px overflow, 0 external requests, I3/I5/I8/I9 clean;"
                " LLM-built / synthetic browser verification (provisional),"
                " 0 expert, $0.00 USD, offline I9, not a gate verdict);"
                " D-192/opt-in flags off, G-01 move off (I6)."
            )
            d210 = (
                " D-209–D-210: A2000 6 GB bench & Stage-1 Workbench closures (D-210):"
                " D-209 routes <10 GB GPU jobs to gpu.a2000:6GB (reserving gpu.3090 for >10 GB training/3090 benches);"
                " live NVIDIA RTX A2000 12GB 3-model profile bench (5 public OOD docs, LLM-built / public-OOD provisional,"
                " 0 expert, $0.00 USD, offline I9, not a gate verdict):"
                " peak allocated 4,771.54 MiB, reserved 5,248.00 MiB (within 5,500 MB budget),"
                " all invariants clean, 0 errors, cache-hit p50 31.45–32.24 ms;"
                " D-210 enforces Stage-1 Workbench priority & closes initial 9 wired rows"
                f" (ED-04, ED-05, AP-03, AP-04, AP-05, OV-01, OV-04, IN-01, LY-01); active docs/todo-0*.md now {fx_ratio_str},"
                " keeping backlog intact while deferring exploratory pilots until Stage-1 delivery finishes;"
                " D-192/opt-in flags off, G-01 move off (I6)."
            )
            d208 = (
                " D-204–D-208: public HF checkpoint, PDF demo & Wave 1 (D-208):"
                " D-201/D-204 gemma-26b+qwen3.8-27b-hq labelled 5,664s/80 open docs"
                " (κ 0.6505; LLM-built public-only provisional, 0 expert, $0.00);"
                " gpt-oss-120b failed warmup across 4 dual-3090 leases→Gemma fallback;"
                " D-206 ModernBERT-large 9-head (40-doc public-ood-eval/3,360s, LLM-built public-only provisional, 0 expert, $0.00):"
                " Role κ 0.7946, Macro-F1 0.8087, ECE 0.0183, Cov 56.90% @ Err 4.08%, Min Mark κ 0.6996;"
                " local HF pkg (no auto-push): ONNX FP32 100.00% parity/1,567s (INT8 excl 69.75%),"
                " 3090 bf16 33.51/42.69 ms (822 MB);"
                " D-205/D-207/D-208 embed-write-demo CC BY 4.0 PDF (163s/6p, 0 prose, 0 px reflow, Legend, D-197/I8, 1440×900/390×844; LLM-built provisional, 0 expert);"
                " Wave 1: 100k bench 74.42 ms/92.23 ms/99.45 ms (<100 ms, 2,978.24 MB, cache 0.0934 ms; synthetic/public-OOD provisional, 0 expert),"
                " stw.signal/v2+service/server.py, DE-06 D-199 paired context+non-move inspector (4/4);"
                " D-192/opt-in flags off, G-01 move off (I6)."
            )
            d203 = (
                " D-200–D-203: <100 ms stack, D-199 v3, D-202 & showcase (D-203):"
                " LY-01 8-mark ONNX batch cut marks med 16.59×–24.66×"
                " (26.64→1.61 ms 12s, 65.50→3.04 ms 30s, 138.73→5.63 ms 60s),"
                " <100 ms e2e (53.18/97.74 ms; synthetic provisional, 0 expert, $0.00);"
                " D-200 caps lanes <=3, shifts to Stage-1 UI (todo-05/todo-06),"
                " unblocks D-199 v3 (d192-consistency-r313-v3: 30 OOD pairs/22d, diff-review/1, 1440×900/390×844; LLM-built provisional, 0 expert, $0.00) & LP-18;"
                " P0 D-201/D-202 public ModernBERT-large 9-head HF (arXiv+Gutenberg, 0 private, 2026-12-28, no auto-push):"
                " Apache-2.0 screen (48/48, 240s/16d, LLM-built public-OOD provisional, 0 expert, $0.00)"
                " missed κ >=0.55 (qwen+ministral 0.5326, qwen+granite 0.5320)→Gemma fallback (gemma-26b+qwen3.8-27b-hq+NOTICE);"
                " D-203 scroll-folding showcase (embed-write-demo, CC BY 4.0 arXiv 2612.25141: 42s/40 scored,"
                " tau 0.7302, T 1.7188, 0 private hits, D-197/I8, 1440×900/390×844; LLM-built provisional, 0 expert, $0.00);"
                " D-192/opt-in flags off, G-01 move off (I6)."
            )
            d199 = (
                " D-199 paired layout, D-192 5-layer + batched NLI & DS-03 8-mark ONNX (D-199):"
                " D-199 supersedes D-198 bubble-quote layout: side-by-side full-segment reviews, in-place highlights"
                " (/work/reviewserver/templates/, no fork; d192-consistency-r313-v3);"
                " D-192 5-layer retrieval stack (<100 ms e2e 63.76/88.73 ms med/p95,"
                " source-coverage 4.95×→2.62 ms; synthetic provisional, 0 expert, $0.00)"
                " + gemma-26b-gguf 160/160 public OOD paraphrases (LLM-built provisional, 0 expert, $0.00):"
                " DeBERTa-NLI AUROC 0.9971/F1 0.9783 cross-doc, 0.9934/0.9655 section-drop;"
                " offline DeBERTa-NLI (--enable-nli default-OFF, batch size 32) cut 5-layer+NLI med 23.62×"
                " (3323.28→140.71 ms, p95 146.11 ms, 3082.38 MiB, 17-signal parity; synthetic provisional, 0 expert);"
                " DS-03 NumPy (50.95×/32.80×; h=64 50ep move F1 0.4369→0.4787, 0.33 ms ONNX) &"
                " 8 G-04 marks on BGE-M3 (40 public OOD/7,581 sents, LLM-built provisional, 0 expert, $0.00):"
                " 7/8 MLP adopted (logreg kept own-conclusion), hedged F1 0.0339→0.5138,"
                " comparative/contrastive 0.2894→0.5666, 8-mark CPU ONNX 1.83/2.14 ms (<5.0 ms PASSED);"
                " D-192/--enable-nli opt-in off, G-01 move off (I6)."
            )
            d198 = (
                " Live distillation, two-layer server & D-197/D-198 (D-198): 40 public OOD docs (7,581s, LLM-built provisional, $0.00):"
                " DS-03/DS-04/PT-05 adopted mlp over logreg (0.4369 vs 0.3659 F1, ONNX CPU 0.35/0.39 ms <5 ms, drift -0.0132);"
                " PT-03 context: logreg +0.0149 neighbours, mlp +0.0020 both;"
                " EX-01/EX-02 128d doc-centered PCA (91 buckets, 8.0x smaller, 2.71x faster p95 19.62 vs 53.20 ms, 0 leaks);"
                " LY-01 loopback server (TwoLayerAnalysisHandler, BAAI/bge-m3+ONNX+RD-01/D-194, opt-in editor/demo/ #paired-signals-panel)"
                " 61.79/69.72 ms med/p95 (<100 ms, synthetic);"
                " D-197 accepted D-192 P1 & mandated objective, non-directive labels;"
                " D-198 shows paired segments together (d192-consistency-r313-v2 rebuilt);"
                " G-04 redundancy opt-in, G-01 move off (I6)."
            )
            d194 = (
                " Gate G-04 passed; G-05 parked, D-196 gq rules (D-194): second passed gate (2/12, D-194/D-191 Option A):"
                " move runs cautious (disagreement 0.2107, accepted error 0.0645 at tau 0.7302/T 1.7188, cov 0.5408);"
                " 7 kept marks (0.0178–0.0681), own-conclusion mark (0.0988 @ 0.50), and objective repetition"
                " (0.0236, OOD-08 bal acc 0.9635 @ 5.5625; G-04.5 operator touchpoint, RD-02 retired) show provisional;"
                " basis: 29 private docs (1348 roles) + 40 public docs (720 pairs), LLM-built + touchpoint;"
                " G-05 parked (D-195, definitions sharpen later), 100% focus on live distillation"
                " (DS-03/DS-04/PT-01–PT-05), two-layer wiring (LY-01–LY-08) & D-192 signals;"
                " D-196 plain gq model claims & no-lease unload; 0/6 live signal flags enabled (I6)."
            )
            d193 = (
                " Gate G-03 passed: BGE-M3 embedding default (D-193): first passed gate (1/12):"
                " keeps BAAI/bge-m3 1024-dim sentences + 128-dim PCA for EX-01"
                " (BM-08 +0.0117/+0.0014, MV-137 +0.0101/+0.0024), drops alt encoders/prefix/late chunking/ZCA/all-but-the-top;"
                " RTX 3090 bf16 warm 0.1987 s/1k, first 1.7067 s/1k, cold 18.9955 s/1k"
                " (17.29 s load accepted for persistent service, 2208.62 MB VRAM);"
                " basis: 521 crowd-labelled public abstracts (3375s) + 24 private LLM-built docs (4165s)"
                " + 1,000-word synthetic GPU bench, 0 expert; G-04.5 (50-flag) & G-05.3 (20-flag) await check/marks, G-01 provisional;"
                " 0/6 live signal flags enabled (I6)."
            )
            d191 = (
                " Burning mode, formal gate runners and distillation wiring (D-191): burning mode & distillation priority"
                " (G-04 ≤10%/10–30%/>30%, concl@0.50; G-01 kept provisional unblocking G-03/G-04/G-05; G-05 D-190 C1;"
                " standing delegation; D-192 4-signal roadmap—fluff/pacing, cross-section consistency, Stage-2 source-coverage—queued behind it):"
                " G-04 runner + LP-27/G-04.5 50-flag redundancy page (awaits check/marks);"
                " G-03 runner + BGE-M3 3090 bf16 (0.1987 s/1k warm, 1.7067 first, 18.9955 cold/17.29s load, 2208.62 MB; awaits G-03.6);"
                " G-05 runner + G-05.3 20-flag sequence-fit page (awaits check/marks) + read-answers compat;"
                " DS-03/DS-04 distillation scheduler & LY-01/PT-05 ModernBERT-large FastPath + 3090 bf16 synth (1540.03 MB, 35.65 ms b=1, 6.52 b=16);"
                " no gate pass, behind flags (I6), unwired, LLM-built/synth/provisional, no expert marks;"
                " no default, flag or gate changed."
            )
            mv123 = (
                " One-shot locked test-half evaluation of MV-135 bundle (MV-123): strong private generalization, read sentences do not score higher (false)"
                " (D-190/D-172, 29 locked test-half docs/603s/2,074 sent, 97.35% cov, $0.00 USD):"
                " readers κ=0.6082 (out 0.0359);"
                " role κ=0.7460 [0.7008, 0.7888], err=0.2107≤0.30, cutoff τ=0.7302 cov=0.5408 err=0.0645;"
                " 7 kept marks κ=0.7738–0.9212, concl κ=0.7953 (err 0.0988@0.50/0.1005@0.450);"
                " read−unread model -0.0690 [-0.1321, +0.0000], reader +0.0066;"
                " unread (n=677, no summary reads) same verdicts;"
                " next: G-01/G-04 Gate-Readiness Brief ([A→H]);"
                " LLM-built/provisional, no person judged a label, not a gate pass, unwired, test half partially read;"
                " no default, flag or gate changed."
            )
            mv154 = (
                " Refined 3-gate limitation mark on held-out public text (MV-154): below agreement bar, no operator page"
                " (D-188/D-189, 40 pub/3,360s: 30 arXiv 2,520 + 10 Gut 840, c2.gemma-26b/c0.qwen3.8-27b-hq, $0.00 USD):"
                " validity measured (0 repairs), 24/24 (6/6 polemic) both readers;"
                " V2 lifts κ 0.3819→0.5280 (Δ +0.1462 [+0.0713, +0.2216]; arXiv 0.4295→0.5335, Gut 0.1940→0.3761),"
                " clears yes-rate 0.0521, beside-role docs 15;"
                " misses κ≥0.60 (0.5280), ratio≤2.0 (2.3654, Gemma 246/Qwen 104), beside-role share≥0.35 (0.2188), beside-role of all≥0.01 (0.0063);"
                " closed terminally per D-189 (no conditional page) → awaits operator ruling on G-05 brief ([A→H]) + MV-123 (test half);"
                " LLM-built/provisional, no person judged a held-out sentence, unwired, test half (29d)/MV-33 (7d) untouched;"
                " no default, flag or gate changed."
            )
            mv153 = (
                " Stage-1 D-161 missing-move operational check (MV-153): insufficient for G-05, adds beyond topic"
                " (D-187, 24 disc/295s → 40 pub/249s, 1,120+872 soft, pure CPU, 0 LLM, $0.00 USD):"
                " OOD-01 at Disc OOF cutoff clears P≥0.70, FF≤1.0 but misses R≥0.50"
                " (cooc P=0.9000/R=0.1366/FF=0.4250, +marks P=0.8966/R=0.1393/FF=0.4500, hyb P=0.8929/R=0.1339/FF=0.4500; FF@R50 1.7000–3.1750);"
                " Task B ΔAUC vs BGE topic +0.1240 [+0.0806, +0.1682] (+marks), +0.1147 [+0.0758, +0.1542] (hyb), marks +0.0257;"
                " next: G-05 Gate-Readiness Brief ([A→H]) + active MV-154 (D-188/D-189);"
                " LLM-built/provisional, no person judged a sentence,"
                " not a G-05 pass, unwired, test half/MV-33 untouched; no default, flag or gate changed."
            )
            mv152 = (
                " Stage-1 comparative D-161-init cross-encoder + MV-148 fusion (MV-152): insufficient"
                " (D-186, 24 disc/5-fold → 40 pub/181+181s, 724+724 top-4, D-161-init ModernBERT-large, 0 LLM, $0.00 USD):"
                " OOF (191s/22d) standalone fallback tau=2.96875 (R=0.1204/P=0.4107/PR=0.3614/ROC=0.7248),"
                " hybrid C=0.1/tau=0.5568 (TP=1/R=0.0052/P=1.0000/PR=0.4198/ROC=0.7565);"
                " OOD-01 standalone 20 flagged (TP=5/FP=7+8, R=0.0276/P=0.2500/FF=0.1750, ΔR=-0.2486 vs MV-149, PR=0.3482/ROC=0.6975),"
                " hybrid 0 flagged (R=0.0000/P=null, ΔR=-0.2762, ΔPR=+0.0339 [0.0007,0.0745] vs MV-148, PR=0.4069/ROC=0.7582),"
                " 468/2,340 ms/doc (46.1×);"
                " closes synthetic placement per D-186 → next: MV-153 (D-187, D-161 missing-move, CPU, $0.00) + G-05 brief;"
                " self-supervised/LLM-built, provisional, no person judged a sentence,"
                " not a G-05 pass, unwired, test half/MV-33 untouched; no default, flag or gate changed."
            )
            mv151 = (
                " Stage-1 self-supervised ModernBERT-large cross-encoder (MV-151): cross-encoder insufficient for G-05"
                " (D-185, 24 disc/5-fold → 40 pub/181+181s, 5,868 sent/arm, offline ModernBERT-large, 0 LLM calls, $0.00 USD):"
                " OOF (104+104s) missed P≥0.70/FF≤1.0, fallback tau 1.0 (TP 1/FP 1, PR-AUC 0.1765, ROC-AUC 0.7497);"
                " OOD-01 zero-shot both arms flagged 0 (R 0.0000, P null, ΔR -0.2762 vs MV-149, ΔPR-AUC -0.0263 vs MV-148 on 1,657 Part B);"
                " desc. PR-AUC 0.1052, ROC-AUC 0.7504, 11.5×–57.3× faster than MV-149;"
                " next: MV-152/D-186 comparative two-paragraph D-161-init cross-encoder (terminal placement run) → MV-153 missing-move + G-05 brief;"
                " self-supervised/LLM-built and provisional, no person judged a sentence,"
                " not a G-05 pass, unwired, test half/MV-33 untouched; no default, flag or gate changed."
            )
            mv150 = (
                " Stage-1 listwise two-layer verification (MV-150): neither verifier valid, not measured"
                " (D-184, 40 pub/181+181s, 408/reader, c0.qwen3.8-27b-hq/c2.gemma-26b, $0.00 USD, zero retraining):"
                " 4/5 bars (missed ≥0.98: Qwen 347/362=0.9586, Gemma 328/362=0.9061);"
                " desc. below MV-149: Qwen R 0.1934 [0.1402, 0.2515]/P 0.8537/FF 0.0250, ΔR -0.0829 [-0.1374, -0.0312];"
                " Gemma R 0.2928/P 0.4862/FF 0.8250; cons. R 0.1602/P 0.9355;"
                " closes zero-shot 26B–27B LLM line (next: MV-151/D-185 ModernBERT-large);"
                " LLM-built/provisional, no person judged a sentence,"
                " not a G-05 pass, unwired, test half/discovery untouched; no default, flag or gate changed."
            )
            mv149 = (
                " Stage-1 graded two-layer placement verification on public text (MV-149): both verifiers valid, graded two-layer insufficient for G-05"
                " (D-183, 40 pub docs, 181+181 sec, 1,494 calls/reader, local c0.qwen3.8-27b-hq/c2.gemma-26b, $0.00 USD, zero retraining):"
                " both cleared 5/5 bars;"
                " Qwen top-4 (≥6) R 0.2762 [0.2043, 0.3543], P 0.8065 [0.6956, 0.9104], FF 0.0750 [0.0000, 0.1500],"
                " PR-AUC 0.6149, ROC-AUC 0.7891, ΔR vs MV-147 +0.0442 [-0.0166, 0.1029];"
                " Gemma (≥6) R 0.3591 (P 0.3963, FF 1.2750);"
                " mean (OOF) PR-AUC 0.6371, ROC-AUC 0.8099, P 0.7966, R 0.2597;"
                " desc. Qwen bimodal (0/7–10, 90 true intruders at 0) despite top-4 ceiling 147/181=81.22% (motivating MV-150/D-184);"
                " strictly LLM-built and provisional, no person judged a sentence,"
                " not a G-05 pass, unwired by design, test half and discovery untouched; no default, flag or gate changed."
            )
            mv139 = (
                " Operator limitation page and MV-140 closure on public text (MV-139): MV-140 closed without a run"
                " (D-167/D-168, $0.00 USD, one person, a chosen sample of 30 public sentences, no rate for all text):"
                " operator answered 28/30 yes/no (11 yes, 17 no, 2 not sure, 0 notes; criticism of other work: no);"
                " both local readers cleared ≥75% where they agreed (10/11=0.9091)"
                " but missed ≥75% on differ (Gemma 8/17=0.4706, Qwen 9/17=0.5294 vs ≥13/17);"
                " the limitation role stays the only limitation label; no default, flag or gate changed."
            )
            mv148 = (
                " Stage-1 local-coherence proposer on discovery and public text (MV-148): partial local-coherence gain, proposer still insufficient"
                " (D-182, 24 priv/191s, 40 pub/181s, pure CPU, $0.00 USD, zero retraining):"
                " Disc ΔPR-AUC +0.0767 [+0.0353, +0.1180] (0.2072→0.2839),"
                " OOD ΔPR-AUC -0.0119 [-0.0583, +0.0340] (0.3228→0.3109),"
                " Δtop-2 +0.0110 [-0.0351, +0.0578] (95/181→97/181=53.59%), no harm;"
                " misses G-05 (P@R50 0.2103/0.3463, FF/doc 13.4583/3.3500)"
                " and top-2 bar (CI lo 0.4521 below 0.70);"
                " desc. top3 125/181=0.6906 [0.6175, 0.7571],"
                " top4 147/181=0.8122 [0.7421, 0.8785] (motivating MV-149/D-183);"
                " strictly LLM-built and provisional, no person judged a sentence,"
                " not a G-05 pass, unwired by design, private test half untouched; no default, flag or gate changed."
            )
            mv147 = (
                " Stage-1 two-layer placement verification on public text (MV-147): both verifiers valid, two-layer insufficient for G-05"
                " (D-181, 40 pub docs, 181+181 sec, 770 calls/reader, local GPUs c0.qwen3.8-27b-hq/c2.gemma-26b, $0.00 USD, zero retraining):"
                " both met 5/5 bars (100%, resolving MV-146);"
                " Qwen top-2 cleared P 0.8077 [0.7000, 0.9216] and FF 0.0750 [0.0000, 0.1750]"
                " but R 0.2320 [0.1667, 0.2971] (TP=42, FP=3+7);"
                " Gemma top-2 P 0.5063/R 0.2210/FF 0.4750; consensus top-2 0.8857/0.1713/0.0500;"
                " proposer ceiling top1 0.4033/top2 0.5470, cond. recall Qwen 43/99=0.4343, Gemma 40/99=0.4040;"
                " strictly LLM-built and provisional, Public OOD-01 only, no person judged a sentence,"
                " not a G-05 pass, unwired by design, test half and discovery untouched; no default, flag or gate changed."
            )
            mv146 = (
                " Stage-1 slow-layer local-LLM placement flagging on public text (MV-146): neither reader valid, bar not measured"
                " (D-180, 40 pub docs, 181 perturbed+181 clean sec, 408 calls/reader, local c0.qwen3.8-27b-hq/c2.gemma-26b, $0.00 USD):"
                " both met 4/5 bars, missed synthetic accuracy ≥0.85 (qwen 11/16=0.6875, gemma 13/16=0.8125);"
                " invalid arms: Qwen TP=27/FP=0 (P 1.0000, R 0.1492 [0.0924, 0.2065], FF 0.0000),"
                " Gemma TP=29/FP=31+31 (P 0.3187, R 0.1602 [0.1092, 0.2197], FF 0.7750),"
                " consensus TP=16/FP=0 (P 1.0000, R 0.0884);"
                " strictly LLM-built and provisional, Public OOD-01 only, no person judged a sentence,"
                " not a G-05 pass, unwired by design, test half and discovery untouched; no default, flag or gate changed."
            )
            mv145 = (
                " Stage-1 operational G-05 placement flagging and funnel recall (MV-145): centering and fast OOF improve flagging, fast insufficient for funnel"
                " (D-179, 24 priv/191+2,966, 40 pub/181+1,476):"
                " centering beats raw BGE-M3 on Disc"
                " (PR-AUC +0.0821 [+0.0593, +0.1151], f@20% +0.0524 [+0.0213, +0.0976])"
                " and OOD (+0.1356 [+0.0982, +0.1819], +0.2320 [+0.1720, +0.2862]);"
                " 5-feature fast OOF logistic (section-z centered margin dominant) beats centered PR-AUC"
                " (+0.0513 [+0.0005, +0.0931]/+0.1001 [+0.0506, +0.1495], f@20% +0.1204/+0.0442)"
                " but misses G-05 (P@R50 0.2535/0.3745, FF/doc 11.04/3.68)"
                " and funnel (0.6492 [lo 0.5869]/0.5525 [lo 0.4581 below 0.70]),"
                " motivating slow-layer fallback; pure CPU ($0.00 USD), strictly LLM-built and provisional,"
                " no person judged a sentence, not a G-05 pass, unwired by design, private test half untouched; no default, flag or gate changed."
            )
            mv144 = (
                " Stage-1 centered BGE-M3, PCA-128 and hybrid placement (MV-144): centering improves placement, 128-dim PCA inconclusive, partial hybrid gain"
                " (D-178, 24 private/191 sec, 40 public/181 sec):"
                " document-mean centering beats raw BGE-M3 on Discovery CV"
                " (home-pair +0.0573 [+0.0449, +0.0699], intruder +0.0109 [-0.0098, +0.0409])"
                " and Public OOD-01 (+0.1124 [+0.0880, +0.1338], +0.0468 [+0.0126, +0.0845]);"
                " 128-dim PCA drops slightly vs 1,024-dim centered (-0.0161 Disc, -0.0115 Pub; descriptive pca256 recovers 0.8247/0.6980);"
                " centered BGE-M3+D-161 improves Discovery intruder AUC (+0.0093 [+0.0015, +0.0251]) with no primary metric harmed;"
                " pure CPU ($0.00 USD), strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass,"
                " unwired by design, private test half untouched; no default, flag or gate changed."
            )
            mv143 = (
                " Stage-1 hybrid BGE-M3 and D-161 placement (MV-143): no clear mark gain, no gain over BGE-M3, BGE-M3 holds and transfers"
                " (D-177, 24 private/191 sec, 40 public/181 sec):"
                " 8 frozen D-161 mark heads give no clear gain (all paired 95% CIs cross zero);"
                " raw BGE-M3+D-161 hybrid misses Discovery home-pair CI lo by 0.0008 (+0.0055 [-0.0008, +0.0125]),"
                " gaining +0.0311 [+0.0166, +0.0450] on Public OOD-01;"
                " raw BGE-M3 clears 0.55 CI lo on both splits (0.7715/0.7433 Disc, 0.5883/0.6724 Pub);"
                " descriptive centered BGE-M3 0.8288/0.7580, 0.7007/0.7063;"
                " pure CPU ($0.00 USD), strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass,"
                " unwired by design, private test half untouched; no default, flag or gate changed."
            )
            mv142 = (
                " Stage-1 structure and role-only placement (MV-142): placement holds and transfers (D-176, MV-141-cleared MV-135 student):"
                " role-only paragraph placement clears lower 95% CI above 0.55 on Discovery CV (24 private docs, 191 sections: student soft"
                " home-pair acc 0.6273, intruder AUC 0.6036) and external Public OOD-01 (40 public docs, 181 sections: 0.6102, 0.6367);"
                " student preserves structure (log-lift transition r 0.9571/0.9407, positional r 0.9894/0.9542);"
                " stickiness or position only (teacher non-self lift +0.0366 Discovery / +0.0636 Public OOD-01, driven by"
                " within-paragraph transitions, while within-section positional lift 95% CIs cross zero on both splits); pure CPU ($0.00 USD),"
                " strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass, unwired by design, private test half untouched;"
                " no default, flag or gate changed."
            )
            mv131 = (
                " Hierarchy and forced-finds, Part 2b (MV-131): judge not admitted (D-175, 40 public OOD-01 docs, 9 D-173 labels):"
                " repaired claude-sonnet-5-5 (JSON-only system prompt, single-block JSON, attempts=2, 3-read majority vote;"
                " 228/228 ok attempt 1, $0.26, D-147 $23.43/$100.00) cleared trial (16/16), repeat (29/30 = 96.7% twice,"
                " 28/29 = 96.6% match), failed synthetic (13/16 = 81.25% vs ≥ 85%), Slice A not evaluated (0/207);"
                " unmodified D-174 c2.gemma-26b/c0.qwen3.8-27b-hq stay valid (4/4 bars) and forced-finds safe (5.9%/3.0% ≤ 15%,"
                " 0 GPU re-runs); LLM-built, provisional, public OOD-01 only, no person judged a sentence or paragraph,"
                " not a gate pass, private test half untouched; closes MV-131 under D-175 terminal one-attempt rule (no further judge retries)."
            )
            mv141 = (
                " Production bundle on public OOD-01 (MV-141): no collapse detected on 40 public docs (3,360 sentences, 2,283 agreed roles,"
                " unseen in training): role kappa 0.7233 (0.6974–0.7482), own-conclusion F1 0.8817 (0.8493–0.9067), all 8 marks"
                " F1 0.8077–0.9263, accepted error E 0.0781 (0.0619–0.0952; tau 0.7302, T 1.7188, $0.00 USD); LLM-built,"
                " public text only, no person judged a sentence; clears MV-135 bundle for MV-123 Step 1 freeze (private test half"
                " closed without authorization)."
            )
            mv135 = (
                " Retrained 9-head model and bundle (MV-135): 15 fold models (MV-134 labels): role no clear difference (-0.0000 private, +0.0020 public),"
                " 7 marks uncertain (no harm shown), own-conclusion usable (0.8162/0.8339); 2/17 collapsed on unseen text despite passing"
                " training checks. All-discovery bundle ready (9/9 heads, tau 0.7302, nested error 10.32%);"
                " LLM-built, no person judged a sentence; public unseen-text check in MV-141."
            )
            mv138 = (
                " Role cut-off, public text (MV-138): the promise does not carry over: E 0.1339 (0.1192–0.1493; 2,283 agreed sentences, 40 public docs;"
                " tau 0.7302, T 1.7188), driven by 2 collapsed fold models (0.6402, 0.3772; other 13: 0.0703–0.0854); LLM-built, no person judged a label;"
                " slow-layer confirmation candidate on unseen text kinds (G-04)."
            )
            ood08 = (
                " Spotting repeated sentences (OOD-08): asking a local model near the fast score’s cut-off shows no gain: balanced accuracy 0.9615, against"
                " 0.9635 for the fast score alone (-0.0021, interval -0.0146 to +0.0115; 720 public pairs, machine-made labels). Only 11 of that"
                " score’s 28 errors lay where the model was asked, so this is not proof of no gain; the fast score alone is the candidate."
            )
            mv137 = (
                " Shorter BGE-M3 embeddings (MV-137): the first 128 principal components, instead of 1,024 dimensions, keep our own roles on both"
                " tasks; that rules out a loss of 0.03 or more, not every loss (naming roles: macro-F1 +0.010, interval -0.016 to +0.038; finding"
                " examples: P@5 +0.002, -0.003 to +0.008). 4,165 private sentences in 24 documents, labelled alike by two local models;"
                " a candidate size, nothing is built."
            )
            mv130 = (
                " Grounds for a claim (MV-130): two local models do not agree on whether they are stated: kappa 0.23 on the claim’s section,"
                " 0.38 on its paragraph (bar ≥ 0.60; 363 claims of 40 public documents). This does not say that claims lack grounds;"
                " no person judged one; nothing is built."
            )
            mv136 = (
                " A candidate mark for stated limitations (MV-136): dropped for good by rule: on 3,360 public sentences two local models, Gemma"
                " and Qwen, agree too little (kappa 0.418, bar ≥ 0.60). No person judged a sentence; not proof that writers state no"
                " limitations; the idea goes on in another form: the operator is asked what counts as a limitation; whether a test follows"
                " depends on the answers."
            )
            mv134 = (
                " Relabelling in the frozen wording (MV-134): two local models, Gemma and Qwen, read the roles and the mark for the"
                " author’s own conclusion; both labels are measured on private and public text (enough answered, stable when"
                " repeated). On private text a role agreed before and now hardly changes (45 of 3,736 sentences), but the role’s training"
                " target changed for 1,061 of 6,037, mostly in which sentences have one agreed role. The weak point is the mark’s width:"
                " Gemma says yes to 36% of private sentences, Qwen to 26%; the 868 where they differ train as half yes, half no and count in no evaluation."
                " No person judged a label; agreement is not correctness; nothing was trained."
            )
            ood07 = (
                " Spotting repeated sentences reworded by new models (OOD-07): the unchanged score cut-off holds, for Gemma’s"
                " paraphrases only: it catches 225 of 240 (recall 0.938, bar ≥ 0.80; -0.019 against Qwen’s for the same public"
                " sentences, interval -0.050 to +0.013); Granite’s recall is clearly lower than Qwen’s, 0.908 (-0.048, interval -0.082 to"
                " -0.013, wholly under zero), and gets no reading; machine-made: models wrote the paraphrases,"
                " no person judged a pair; repetition by real writers is not measured; the cut-off stays a candidate."
            )
            bm09 = (
                " Late chunking for the embedding model BGE-M3 (BM-09): on public abstracts of papers, not reports, with roles"
                " labelled by crowd annotators, people outside this project, reading the whole abstract is no better than the sentence"
                " alone at finding examples, taken only from the same fifth of their abstracts (P@5, the share of the five nearest with the"
                " same role, 0.540 against 0.562; -0.022, interval -0.031 to -0.013; 3,375 sentences; bar ≥ 0.03); the gain without"
                " this control (BM-07) is not seen here, so late chunking leaves the list of candidates; no default, flag or gate changed."
            )
            bm08 = (
                " Whitening and fewer dimensions for BGE-M3 (BM-08): on the same abstracts and labels, whitening and removing the top"
                " two directions are no better than the plain vector for roles (macro-F1 -0.016 and -0.013 against 0.633)"
                " or examples from anywhere (P@5 -0.067 and -0.020 against 0.474; bar ≥ 0.03); the first 512, 256"
                " and 128 principal components keep the role on both: a loss of 0.03 or more is ruled out, not a smaller one; 128 is only"
                " a candidate for a smaller index; nothing is shown about our own roles; no default, flag or gate changed."
            )
            bm07 = (
                " Context for BGE-M3 (BM-07): on the same abstracts and labels, the sentence before as a prefix helps neither roles"
                " nor examples and lowers the role figure (macro-F1 -0.041 against 0.633 for the sentence alone);"
                " late chunking, which reads the whole abstract, is no better for roles (+0.006) and finds better examples"
                " (P@5 +0.035 against 0.474), but not at an equal place in the abstract (BM-09);"
                " no default, flag or gate changed."
            )
            bm06 = (
                " Two newer embedding models against BGE-M3 (BM-06): on the same abstracts and labels, neither Qwen3-Embedding-0.6B nor modernbert-embed-base"
                " is better than BGE-M3, for roles (macro-F1 -0.017 and -0.002 against its 0.579, 3,375 sentences; neither is shown"
                " to be worse) or for examples with the same role (P@5 -0.030 and -0.030 against 0.474; bar ≥ 0.03); both leave the"
                " list of candidates unless a decision gives a new reason; no default, flag or gate changed."
            )
            bm02 = (
                " Two support checkers against people’s labels (BM-02): on public biomedical abstracts, not reports, labelled by"
                " SciFact’s annotators, people outside this project, FactCG and an NLI model, given the abstract, tell supported"
                " claims from the rest (ROC-AUC 0.89 and 0.88, 1,259 pairs; bar ≥ 0.80; the NLI model did not see the end of 166"
                " abstracts), but neither finds the evidence sentence better than plain similarity (mean average precision +0.005"
                " and -0.007 against it, 508 pairs; bar ≥ 0.05); neither is offered again as evidence about support without a new reason;"
                " nothing is shown about our own pairs; no flag, gate or threshold changed."
            )
            mv133 = (
                " Claude Sonnet as outside judge (MV-133): in a repeat check 57 of 60 votes were the same (bar ≥ 53), but"
                " steady is not the same as right; where the two local reader models, Qwen and Gemma, differ, it sides with Qwen"
                " on 24 of 40 public sentences, with Gemma on 10, which does not show that Qwen is right; no difference between role wordings is shown, and"
                " it is not independent there: Claude wrote the candidates; windows of several sentences were not measured;"
                " Haiku, the other Claude model, was not admitted; no judge is supported for a verdict on a single"
                " sentence; the wording stays M."
            )
            mv132 = (
                " Two outside AI judges beside the two local readers (MV-132): on 200 public sentences no"
                " difference between the wordings is shown; where the readers differ, both side with Qwen on 20 of 40, with Gemma"
                " on 8 (12 and 5 when the question changed), which does not show that Qwen is right; decides nothing"
                " about the wording."
            )
            mv127 = (
                " Wording of the eight roles, two rounds (MV-127): wording M is kept because it removes two"
                " contradictions and passes every bar, not shown to agree better than the present one (kappa 0.628"
                " against 0.627, 2,612 sentences); background and comparison are weak (0.56, 0.59; bar 0.60), accepted by the"
                " operator’s ruling, not a measurement; not a gate result."
            )
            mv128 = (
                " A candidate mark for the author’s own conclusion (MV-128): the two local readers agree, kappa 0.64"
                " (bar ≥ 0.60) on 2,614 sentences, but 0.55 on scientific papers alone; Gemma says yes to 909, Qwen to"
                " 582; a candidate when it was read."
            )
            mv126 = (
                " Public role labels (OOD-05) added to training (MV-126): role kappa +0.036 (+0.005 to +0.072) on 890"
                " sentences in clean public sections, +0.001 on all 2,171; without one failed model the interval includes"
                " 0 (audit); the comparison mark got worse (-0.12); a fragile gain on clean public sections only."
            )
            three, older_two = mv133 + mv132 + mv127, mv128 + mv126
            ood06 = (
                " Private repetition cut-off on public text, not refit (OOD-06): on 40 public documents it catches 459/480"
                " paraphrases and spares 100/108 recap and 233/240 same-topic pairs (each bar ≥ 0.80); only paraphrases by"
                " the same two models, not repetitions people write; recap in prose unmeasured; bars reached."
            )
            mv125 = (
                " The fact checker FactCG, called as its authors do (MV-125): the negatives of MV-115 (support for a claim,"
                " 250 paragraphs) and MV-121 (misplaced sentences, 5,208 items) hold; alone it is at chance on MV-115 (Recall@5 0.12"
                " against 0.11, the auditor’s post hoc figure); a finding on these data, not FactCG in general (audit)."
            )
            ood05 = (
                " Role labels on public text (OOD-05): 639 of 837 sentences from 39 public documents kept, where two reads"
                " by one model agree (stable, not shown correct); no usable mark labels; no model trained in this run;"
                " not a gate result."
            )
            ood04 = (
                " Repetition versus recap on public text (OOD-04): ROC-AUC 0.99 of the zero-shot NLI score, 828 pairs"
                " from 40 public documents, so the ranking transfers; a working cut-off had to be refit on the public"
                " labels: transfer-only reading partial (audit); recap in prose unmeasured; bar reached only with that refit."
            )
            mv122 = (
                " Trained checkpoint for the one-shot test-half evaluation (MV-122): 6,037 LLM-labelled sentences;"
                " evaluation not run, the operator’s to open; few of the 53 agreed certainty-mark positives read under"
                " the new definition (audit); not a gate result."
            )
            mv120 = (
                " Spotting model-default style on two unseen model families (MV-120): ROC-AUC 0.85 (bar ≥ 0.75),"
                " 459 rewritten sentences; on untouched text 150.31 false flags per document (bar ≤ 5.0), recall at"
                " that bar about 0.2 to 0.3, imprecise (audit); bar reached on signal, missed on flag volume."
            )
            mv121 = (
                " Misplaced sentences, NLI features added (MV-121): precision 0.78 at recall 0.50, 1.42 false flags per"
                " document (bar ≤ 1.0), 5,208 items; negative, bar missed."
            )
            mv119 = (
                " Support for a claim, 40 candidates reranked by LLMs (MV-119): Recall@5 0.68 (bar ≥ 0.80),"
                " 250 paragraphs; negative, bar missed."
            )
            # An outcome that every shown result shares is said once, in the head (`head`): not again in a
            # sentence. With results of other outcomes beside them, each sentence says its own.
            short09, short08, short07 = (said.replace("; no default, flag or gate changed.", ".") for said in (bm09, bm08, bm07))
            self.assertNotEqual((short09, short08, short07), (bm09, bm08, bm07))
            newest = html.unescape(self._paragraph(html_text, "Newest results"))
            # The page of the pinned state: the newest fits the paragraph (VF-09 Stage-1 proposals refresh).
            self.assertEqual(newest, head + vf09)
            self.assertEqual(html_text.count("no default, flag or gate changed"), 0)
            # Each result has a short paragraph of its own (R313/A624): no block of several results.
            self.assertEqual(html.unescape(html_text).count(f"<p>{vf09.strip()}</p>"), 1)
            # While every shown result has that outcome, the head says it for all of them.
            before_ood07 = build_dev_log.render_html(
                build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md"),
                build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100),
                [r for item, r in readings.items() if item not in ("OOD-07", "MV-134", "MV-136", "MV-130", "MV-137", "OOD-08", "MV-138", "MV-135", "MV-141", "MV-131", "MV-142", "MV-143", "MV-144", "MV-145", "MV-146", "MV-147", "MV-148", "MV-139", "MV-149", "MV-150", "MV-151", "MV-152", "MV-153", "MV-154", "MV-123", "D-191", "D-193", "D-194", "D-198", "D-199", "D-203", "D-208", "D-210", "LY-08", "IR-04", "VF-09")],
                row_states={"MV-127": True},
            )
            self.assertEqual(
                self._paragraph(before_ood07, "Newest results"), " (provisional; no default, flag or gate changed)." + short09 + short08 + short07
            )
            self.assertEqual(before_ood07.count("no default, flag or gate changed"), 1)
            # MV-134 (its audit, PR #1711): what hardly changes never stands without what moves and without the
            # mark's width, in that order and in the same place; who read the labels is said, and that no person did.
            for where in (readings["MV-134"]["tldr"], f'{readings["MV-134"]["verdict"]} {readings["MV-134"]["row"]}', readings["MV-134"]["reading"]):
                self.assertRegex(where, r"(?i)private.*\b45(?:/| of )3,736\b.*\b1,061(?:/| of )6,037\b.*mark['’]s width.*(?:36%|0\.3611).*(?:26%|0\.2570).*\b868\b")
                self.assertIn("no person judged a label", where.lower())
                self.assertNotRegex(where, r"\b(?:better|improved?|correct|right)\b")
            # Private and public are never pooled: the figures on the page are the private ones alone.
            for pooled in ("9,397", "5,787", "1,530", "1,351"):
                self.assertNotIn(pooled, html_text + readings["MV-134"]["reading"])
            # MV-136 (its audit, PR #1714): the end never stands without the agreement beside its bar. It is an end by
            # the rule: nowhere does the page say that the mark is wrong or that writers do not state limitations.
            # The other two failed conditions, each beside its bar, and each reader's yes are in the reading.
            for where in (readings["MV-136"]["tldr"], f'{readings["MV-136"]["verdict"]} {readings["MV-136"]["row"]}', readings["MV-136"]["reading"]):
                self.assertRegex(where, r"dropped\b.*\bkappa 0\.41(?:8|79)\b.{0,8}\b0\.60\b")
                self.assertNotRegex(where, r"\b(?:wrong|useless|because|shows?|never)\b")
            self.assertRegex(readings["MV-136"]["reading"], r"\b21 of 84\b.*\b0\.2500 \(bar 0\.35\).*\b0\.0063 of all sentences \(bar 0\.01\).*\bGemma 8\.6%.*\bQwen 2\.7%")
            # The review of PR #1717: who the two models are; and "dropped for good" stands nowhere without what became
            # of the idea (D-167, D-168). Of the operator's page nothing else is said while it is being answered.
            self.assertIn("two local models, Gemma and Qwen, agree too little", mv136)
            for said in ("dropped for good by rule", "No person judged a sentence", "not proof that writers state no limitations"):
                self.assertIn(said, mv136)
            for where in (mv136, readings["MV-136"]["reading"]):
                self.assertEqual(where.count("dropped for good"), 1)
                self.assertRegex(where, r"dropped for good\b.*\bthe idea goes on in another form\b")
            self.assertIn("the operator is asked what counts as a limitation; whether a test follows depends on the answers.", mv136)
            for private in ("MV-139", "MV-140", "8.6%", "2.7%", "differ on", "chosen", "30 sentences"):
                self.assertNotIn(private, mv136)
            for private in ("8.6%", "2.7%"):
                self.assertNotIn(private, html_text)
            # MV-130 (its audit, PR #1721): no agreement at either level, and never that claims lack grounds.
            for where in (readings["MV-130"]["tldr"], f'{readings["MV-130"]["verdict"]} {readings["MV-130"]["row"]}', readings["MV-130"]["reading"]):
                self.assertRegex(where, r"\b0\.2(?:3|261)\b.*\bsection\b.*\b0\.3(?:8|763)\b.*\bparagraph\b.*\bbar (?:≥ )?0\.60\b|\b0\.2261 section, 0\.3763 paragraph, bar ≥ 0\.60")
            for where in (readings["MV-130"]["tldr"], readings["MV-130"]["reading"]):
                self.assertRegex(where, r"does not say that (?:the )?claims lack grounds")
                self.assertRegex(where, r"no person judged (?:one|a claim)")
            # MV-137 (its audit, PR #1723): "keeps" never stands without what it leaves open, both tasks have their
            # interval, and the 128 are principal components, as the record has them, not the first 128 numbers.
            for where in (readings["MV-137"]["tldr"], readings["MV-137"]["reading"]):
                self.assertRegex(where, r"keeps? (?:our own roles|the role) on both tasks\b.*\bloss of 0\.03 or more\b.*\bnot every loss\b")
                self.assertIn("labelled alike by two local models", where)
                self.assertNotRegex(where, r"\b(?:better|improved?|gain|correct)\b")
            for where in (readings["MV-137"]["tldr"], readings["MV-137"]["verdict"], readings["MV-137"]["reading"]):
                self.assertRegex(where, r"\bfirst (?:128 )?(?:principal )?components\b")
            self.assertIn("a candidate size, nothing is built", mv137)
            # OOD-08 (its audit, PR #1722): "no gain shown" is not "no gain", and whose labels they are.
            for where in (readings["OOD-08"]["tldr"], f'{readings["OOD-08"]["verdict"]} {readings["OOD-08"]["row"]}', readings["OOD-08"]["reading"]):
                self.assertRegex(where, r"\bno gain shown\b|\bshows no gain\b")
                self.assertRegex(where, r"-0\.0021(?:, interval -0\.0146 to \+0\.0115| \[-0\.0146, 0\.0115\])")
            for where in (readings["OOD-08"]["tldr"], readings["OOD-08"]["reading"]):
                self.assertRegex(where, r"\b11 of (?:the fast|that) score[’']s 28 errors lay where the model was asked\b")
                self.assertIn("not proof of no gain", where)
                self.assertIn("machine-made labels", where)
            # MV-138 (its audit, PR #1729): "the promise does not carry over" with the 2 collapsed fold models vs the other 13.
            for where in (readings["MV-138"]["tldr"], readings["MV-138"]["reading"]):
                self.assertIn("the promise does not carry over", where)
                self.assertIn("0.1339", where)
                self.assertIn("0.6402", where)
                self.assertIn("0.3772", where)
                self.assertIn("0.0703–0.0854", where)
                self.assertIn("no person judged a label", where)
            # MV-135 (its audits, PR #1726 and PR #1731): 2/17 collapse and step 3 checked on public text in MV-141.
            for where in (mv135, readings["MV-135"]["reading"]):
                self.assertIn("no clear difference", where)
                self.assertIn("uncertain", where)
                self.assertIn("usable", where)
                self.assertIn("0.8162", where)
                self.assertIn("0.8339", where)
                self.assertIn("10.32%", where)
                self.assertIn("MV-141", where)
                self.assertIn("no person judged a sentence", where)
                self.assertNotIn("checks public text next", where)
                self.assertNotIn("checks it on public text next", where)
            # MV-141 (its audit, PR #1735): no collapse detected on public OOD-01, clears MV-135 bundle for MV-123 Step 1 freeze.
            for where in (mv141, readings["MV-141"]["reading"]):
                self.assertIn("0.7233", where)
                self.assertIn("0.8817", where)
                self.assertIn("0.8077–0.9263", where)
                self.assertIn("0.0781", where)
                self.assertIn("0.7302", where)
                self.assertIn("1.7188", where)
                self.assertIn("public text only", where)
                self.assertIn("no person judged a sentence", where)
            # MV-131 Part 2b (its audit, PR #1744): judge_not_admitted, closes MV-131 under D-175 terminal rule;
            # repaired Sonnet passes trial/repeat but fails synthetic (13/16 = 81.25%); unmodified D-174 local readers stay valid & safe.
            for where in (mv131, readings["MV-131"]["reading"]):
                self.assertIn("D-175", where)
                self.assertIn("D-174", where)
                self.assertIn("228/228", where)
                self.assertIn("16/16", where)
                self.assertIn("29/30", where)
                self.assertIn("96.7%", where)
                self.assertIn("28/29", where)
                self.assertIn("96.6%", where)
                self.assertIn("13/16", where)
                self.assertIn("81.25%", where)
                self.assertIn("0/207", where)
                self.assertIn("5.9%", where)
                self.assertIn("3.0%", where)
                self.assertIn("$0.26", where)
                self.assertIn("23.43", where)
                self.assertIn("closes MV-131", where)
                self.assertIn("no person judged a sentence or paragraph", where)
            self.assertIn("judge not admitted", mv131)
            self.assertIn("private test half untouched", mv131)
            self.assertIn("judge_not_admitted", readings["MV-131"]["reading"])
            self.assertIn("test_half untouched", readings["MV-131"]["reading"])
            # MV-142 Step 2 (its audit, PR #1747): three frozen D-176 verdicts and full basis/limits.
            for where in (mv142, readings["MV-142"]["reading"]):
                self.assertIn("0.6273", where)
                self.assertIn("0.6036", where)
                self.assertIn("0.6102", where)
                self.assertIn("0.6367", where)
                self.assertIn("0.9571", where)
                self.assertIn("0.9407", where)
                self.assertIn("0.9894", where)
                self.assertIn("0.9542", where)
                self.assertIn("+0.0366", where)
                self.assertIn("+0.0636", where)
                self.assertIn("within-paragraph transitions", where)
                self.assertIn("cross zero on both splits", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("strictly LLM-built and provisional", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
                self.assertIn("unwired by design", where)
            self.assertIn("placement holds and transfers", mv142)
            self.assertIn("student preserves structure", mv142)
            self.assertIn("stickiness or position only", mv142)
            self.assertIn("private test half untouched", mv142)
            self.assertIn("placement_holds_and_transfers", readings["MV-142"]["reading"])
            self.assertIn("student_preserves_structure", readings["MV-142"]["reading"])
            self.assertIn("stickiness_or_position_only", readings["MV-142"]["reading"])
            self.assertIn("test_half untouched", readings["MV-142"]["reading"])
            # MV-143 Step 2 (its audit, PR #1750): three frozen D-177 verdicts and full basis/limits.
            for where in (mv143, readings["MV-143"]["reading"]):
                self.assertIn("8 frozen D-161 mark heads", where)
                self.assertIn("all paired 95% CIs cross zero", where)
                self.assertIn("0.0008", where)
                self.assertIn("+0.0055 [-0.0008, +0.0125]", where)
                self.assertIn("+0.0311 [+0.0166, +0.0450]", where)
                self.assertIn("0.7715", where)
                self.assertIn("0.7433", where)
                self.assertIn("0.5883", where)
                self.assertIn("0.6724", where)
                self.assertIn("0.8288", where)
                self.assertIn("0.7580", where)
                self.assertIn("0.7007", where)
                self.assertIn("0.7063", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("strictly LLM-built and provisional", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
                self.assertIn("unwired by design", where)
            self.assertIn("no clear mark gain", mv143)
            self.assertIn("no gain over BGE-M3", mv143)
            self.assertIn("BGE-M3 holds and transfers", mv143)
            self.assertIn("private test half untouched", mv143)
            self.assertIn("no_clear_mark_gain", readings["MV-143"]["reading"])
            self.assertIn("no_gain_over_bge", readings["MV-143"]["reading"])
            self.assertIn("bge_holds_and_transfers", readings["MV-143"]["reading"])
            self.assertIn("test_half untouched", readings["MV-143"]["reading"])
            # MV-144 Step 2 (its audit, PR #1753): three frozen D-178 verdicts and full basis/limits.
            for where in (mv144, readings["MV-144"]["reading"]):
                self.assertIn("+0.0573 [+0.0449, +0.0699]", where)
                self.assertIn("+0.0109 [-0.0098, +0.0409]", where)
                self.assertIn("+0.1124 [+0.0880, +0.1338]", where)
                self.assertIn("+0.0468 [+0.0126, +0.0845]", where)
                self.assertIn("-0.0161", where)
                self.assertIn("-0.0115", where)
                self.assertIn("0.8247", where)
                self.assertIn("0.6980", where)
                self.assertIn("+0.0093 [+0.0015, +0.0251]", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("strictly LLM-built and provisional", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
                self.assertIn("unwired by design", where)
            self.assertIn("centering improves placement", mv144)
            self.assertIn("128-dim PCA inconclusive", mv144)
            self.assertIn("partial hybrid gain", mv144)
            self.assertIn("private test half untouched", mv144)
            self.assertIn("centering_improves_placement", readings["MV-144"]["reading"])
            self.assertIn("pca128_inconclusive", readings["MV-144"]["reading"])
            self.assertIn("partial_hybrid_gain", readings["MV-144"]["reading"])
            self.assertIn("test_half untouched", readings["MV-144"]["reading"])
            # MV-145 Step 2 (its audit, PR #1756): three frozen D-179 verdicts and full basis/limits.
            for where in (mv145, readings["MV-145"]["reading"]):
                self.assertIn("+0.0821 [+0.0593, +0.1151]", where)
                self.assertIn("+0.0524 [+0.0213, +0.0976]", where)
                self.assertIn("+0.1356 [+0.0982, +0.1819]", where)
                self.assertIn("+0.2320 [+0.1720, +0.2862]", where)
                self.assertIn("+0.0513 [+0.0005, +0.0931]", where)
                self.assertIn("+0.1001 [+0.0506, +0.1495]", where)
                self.assertIn("0.2535", where)
                self.assertIn("0.3745", where)
                self.assertIn("11.04", where)
                self.assertIn("3.68", where)
                self.assertIn("0.6492", where)
                self.assertIn("0.5869", where)
                self.assertIn("0.5525", where)
                self.assertIn("0.4581 below 0.70", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("strictly LLM-built and provisional", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
                self.assertIn("unwired by design", where)
            self.assertIn("centering and fast OOF improve flagging", mv145)
            self.assertIn("fast insufficient for funnel", mv145)
            self.assertIn("private test half untouched", mv145)
            self.assertIn("centering_improves_flagging", readings["MV-145"]["reading"])
            self.assertIn("fast_oof_improves_flagging", readings["MV-145"]["reading"])
            self.assertIn("fast_insufficient_for_funnel", readings["MV-145"]["reading"])
            self.assertIn("test_half untouched", readings["MV-145"]["reading"])
            # MV-146 Step 2 (its audit, PR #1759): two frozen D-180 verdicts and full basis/limits.
            for where in (mv146, readings["MV-146"]["reading"]):
                self.assertIn("408 calls/reader", where)
                self.assertIn("c0.qwen3.8-27b-hq", where)
                self.assertIn("c2.gemma-26b", where)
                self.assertIn("0.6875", where)
                self.assertIn("0.8125", where)
                self.assertIn("0.1492 [0.0924, 0.2065]", where)
                self.assertIn("0.1602 [0.1092, 0.2197]", where)
                self.assertIn("0.3187", where)
                self.assertIn("0.7750", where)
                self.assertIn("0.0884", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("strictly LLM-built and provisional", where)
                self.assertIn("Public OOD-01 only", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
                self.assertIn("unwired by design", where)
            self.assertIn("neither reader valid, bar not measured", mv146)
            self.assertIn("test half and discovery untouched", mv146)
            self.assertIn("neither_reader_valid", readings["MV-146"]["reading"])
            self.assertIn("not_measured", readings["MV-146"]["reading"])
            self.assertIn("test_half & discovery untouched", readings["MV-146"]["reading"])
            # MV-147 Step 2 (its audit, PR #1762): two frozen D-181 verdicts and full basis/limits.
            for where in (mv147, readings["MV-147"]["reading"]):
                self.assertIn("770 calls/reader", where)
                self.assertIn("c0.qwen3.8-27b-hq", where)
                self.assertIn("c2.gemma-26b", where)
                self.assertIn("5/5 bars", where)
                self.assertIn("100%", where)
                self.assertIn("0.8077 [0.7000, 0.9216]", where)
                self.assertIn("0.0750 [0.0000, 0.1750]", where)
                self.assertIn("0.2320 [0.1667, 0.2971]", where)
                self.assertIn("0.5063", where)
                self.assertIn("0.2210", where)
                self.assertIn("0.4750", where)
                self.assertIn("0.8857", where)
                self.assertIn("0.1713", where)
                self.assertIn("0.0500", where)
                self.assertIn("0.4033", where)
                self.assertIn("0.5470", where)
                self.assertIn("0.4343", where)
                self.assertIn("0.4040", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("zero retraining", where)
                self.assertIn("strictly LLM-built and provisional", where)
                self.assertIn("Public OOD-01 only", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
                self.assertIn("unwired by design", where)
            self.assertIn("both verifiers valid, two-layer insufficient for G-05", mv147)
            self.assertIn("test half and discovery untouched", mv147)
            self.assertIn("both_verifiers_valid", readings["MV-147"]["reading"])
            self.assertIn("two_layer_insufficient_for_g05", readings["MV-147"]["reading"])
            self.assertIn("test_half & discovery untouched", readings["MV-147"]["reading"])
            # MV-148 Step 2 (its audit, PR #1765): two frozen D-182 verdicts and full basis/limits.
            for where in (mv148, readings["MV-148"]["reading"]):
                self.assertIn("+0.0767 [+0.0353, +0.1180]", where)
                self.assertIn("-0.0119 [-0.0583, +0.0340]", where)
                self.assertIn("+0.0110 [-0.0351, +0.0578]", where)
                self.assertIn("53.59%", where)
                self.assertIn("0.2103", where)
                self.assertIn("0.3463", where)
                self.assertIn("13.4583", where)
                self.assertIn("3.3500", where)
                self.assertIn("0.4521", where)
                self.assertIn("0.6906 [0.6175, 0.7571]", where)
                self.assertIn("0.8122 [0.7421, 0.8785]", where)
                self.assertIn("pure CPU", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("zero retraining", where)
                self.assertIn("strictly LLM-built and provisional", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
                self.assertIn("unwired by design", where)
            self.assertIn("partial local-coherence gain, proposer still insufficient", mv148)
            self.assertIn("private test half untouched", mv148)
            self.assertIn("partial_local_coherence_gain", readings["MV-148"]["reading"])
            self.assertIn("proposer_still_insufficient", readings["MV-148"]["reading"])
            self.assertIn("test_half untouched", readings["MV-148"]["reading"])
            # MV-139 / MV-140 closure (D-167, D-168): operator answers, full basis, D-168 closure.
            for where in (mv139, readings["MV-139"]["reading"]):
                self.assertIn("28/30", where)
                self.assertIn("11 yes", where)
                self.assertIn("17 no", where)
                self.assertIn("2 not sure", where)
                self.assertIn("0 notes", where)
                self.assertIn("one person, a chosen sample", where)
                self.assertIn("10/11", where)
                self.assertIn("8/17", where)
                self.assertIn("9/17", where)
                self.assertIn("13/17", where)
                self.assertIn("$0.00 USD", where)
            self.assertIn("the limitation role stays the only limitation label", mv139)
            self.assertIn("state_limitation_or_caveat", readings["MV-139"]["reading"])
            # MV-149 Step 2 (its audit, PR #1769): two frozen D-183 verdicts and full basis/limits.
            for where in (mv149, readings["MV-149"]["reading"]):
                self.assertIn("1,494 calls/reader", where)
                self.assertIn("5/5", where)
                self.assertIn("0.2762 [0.2043, 0.3543]", where)
                self.assertIn("0.8065 [0.6956, 0.9104]", where)
                self.assertIn("0.0750 [0.0000, 0.1500]", where)
                self.assertIn("0.6149", where)
                self.assertIn("0.7891", where)
                self.assertIn("+0.0442 [-0.0166, 0.1029]", where)
                self.assertIn("0.3591", where)
                self.assertIn("0.3963", where)
                self.assertIn("1.2750", where)
                self.assertIn("0.6371", where)
                self.assertIn("0.8099", where)
                self.assertIn("0.7966", where)
                self.assertIn("0.2597", where)
                self.assertIn("90 true intruders at 0", where)
                self.assertIn("81.22%", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("zero retraining", where)
                self.assertIn("strictly LLM-built and provisional", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
                self.assertIn("unwired by design", where)
            self.assertIn("both verifiers valid, graded two-layer insufficient for G-05", mv149)
            self.assertIn("test half and discovery untouched", mv149)
            self.assertIn("both_verifiers_valid", readings["MV-149"]["reading"])
            self.assertIn("graded_two_layer_insufficient_for_g05", readings["MV-149"]["reading"])
            self.assertIn("test_half & discovery untouched", readings["MV-149"]["reading"])
            # MV-150 Step 2 (its audit, PR #1772): two frozen D-184 verdicts, closure, and full basis/limits.
            for where in (mv150, readings["MV-150"]["reading"]):
                self.assertIn("4/5", where)
                self.assertIn("0.9586", where)
                self.assertIn("0.9061", where)
                self.assertIn("0.1934 [0.1402, 0.2515]", where)
                self.assertIn("0.8537", where)
                self.assertIn("0.0250", where)
                self.assertIn("-0.0829 [-0.1374, -0.0312]", where)
                self.assertIn("0.2928", where)
                self.assertIn("0.4862", where)
                self.assertIn("0.8250", where)
                self.assertIn("0.1602", where)
                self.assertIn("0.9355", where)
                self.assertIn("26B–27B", where)
                self.assertIn("MV-151", where)
                self.assertIn("D-185", where)
                self.assertIn("ModernBERT-large", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("zero retraining", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
            self.assertIn("neither verifier valid, not measured", mv150)
            self.assertIn("test half/discovery untouched", mv150)
            self.assertIn("neither_verifier_valid", readings["MV-150"]["reading"])
            self.assertIn("not_measured", readings["MV-150"]["reading"])
            self.assertIn("test_half & discovery untouched", readings["MV-150"]["reading"])
            # MV-151 Step 2 (its audit, PR #1775): frozen D-185 verdict, D-186 terminal pivot, and full basis/limits.
            for where in (mv151, readings["MV-151"]["reading"]):
                self.assertIn("0.1765", where)
                self.assertIn("0.7497", where)
                self.assertIn("0.0000", where)
                self.assertIn("-0.2762", where)
                self.assertIn("-0.0263", where)
                self.assertIn("1,657", where)
                self.assertIn("0.1052", where)
                self.assertIn("0.7504", where)
                self.assertIn("11.5×–57.3×", where)
                self.assertIn("MV-152", where)
                self.assertIn("D-186", where)
                self.assertIn("MV-153", where)
                self.assertIn("ModernBERT-large", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
            self.assertIn("cross-encoder insufficient for G-05", mv151)
            self.assertIn("test half/MV-33 untouched", mv151)
            self.assertIn("xenc_insufficient_for_g05", readings["MV-151"]["reading"])
            self.assertIn("test_half & MV-33 untouched", readings["MV-151"]["reading"])
            # MV-152 Step 2 (its audit, PR #1780): frozen D-186 verdict, terminal synthetic placement closure, D-187 MV-153 pivot, and full basis/limits.
            for where in (mv152, readings["MV-152"]["reading"]):
                self.assertIn("2.96875", where)
                self.assertIn("0.1204", where)
                self.assertIn("0.4107", where)
                self.assertIn("0.3614", where)
                self.assertIn("0.7248", where)
                self.assertIn("0.5568", where)
                self.assertIn("0.0052", where)
                self.assertIn("1.0000", where)
                self.assertIn("0.4198", where)
                self.assertIn("0.7565", where)
                self.assertIn("0.0276", where)
                self.assertIn("0.2500", where)
                self.assertIn("0.1750", where)
                self.assertIn("-0.2486", where)
                self.assertIn("0.3482", where)
                self.assertIn("0.6975", where)
                self.assertIn("0.0000", where)
                self.assertIn("-0.2762", where)
                self.assertIn("+0.0339", where)
                self.assertIn("0.4069", where)
                self.assertIn("0.7582", where)
                self.assertIn("468", where)
                self.assertIn("2,340", where)
                self.assertIn("46.1×", where)
                self.assertIn("D-186", where)
                self.assertIn("MV-153", where)
                self.assertIn("D-187", where)
                self.assertIn("ModernBERT-large", where)
                self.assertIn("$0.00", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
            self.assertIn("closes synthetic placement per D-186", mv152)
            self.assertIn("test half/MV-33 untouched", mv152)
            self.assertIn("comp_xenc_insufficient_close_synthetic_placement", readings["MV-152"]["reading"])
            self.assertIn("test_half & MV-33 untouched", readings["MV-152"]["reading"])
            # MV-153 Step 2 (its audit, PR #1784): frozen D-187 verdicts, G-05 Gate-Readiness Brief, active MV-154 (D-188/D-189), and full basis/limits.
            for where in (mv153, readings["MV-153"]["reading"]):
                self.assertIn("0.9000", where)
                self.assertIn("0.1366", where)
                self.assertIn("0.4250", where)
                self.assertIn("0.8966", where)
                self.assertIn("0.1393", where)
                self.assertIn("0.4500", where)
                self.assertIn("0.8929", where)
                self.assertIn("0.1339", where)
                self.assertIn("+0.1240 [+0.0806, +0.1682]", where)
                self.assertIn("+0.1147 [+0.0758, +0.1542]", where)
                self.assertIn("+0.0257", where)
                self.assertIn("D-187", where)
                self.assertIn("G-05 Gate-Readiness Brief", where)
                self.assertIn("MV-154", where)
                self.assertIn("D-188/D-189", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("no person judged a sentence", where)
                self.assertIn("not a G-05 pass", where)
            self.assertIn("insufficient for G-05, adds beyond topic", mv153)
            self.assertIn("test half/MV-33 untouched", mv153)
            self.assertIn("missing_move_insufficient_for_g05", readings["MV-153"]["reading"])
            self.assertIn("d161_moves_add_beyond_topic", readings["MV-153"]["reading"])
            self.assertIn("test_half & MV-33 untouched", readings["MV-153"]["reading"])
            # MV-154 Step 2 (its audit, PR #1787): frozen D-188/D-189 verdict, terminal closure without operator page, G-05 brief + MV-123 test_half awaiting ruling, and full basis/limits.
            for where in (mv154, readings["MV-154"]["reading"]):
                self.assertIn("0.3819", where)
                self.assertIn("0.5280", where)
                self.assertIn("+0.1462 [+0.0713, +0.2216]", where)
                self.assertIn("0.4295", where)
                self.assertIn("0.5335", where)
                self.assertIn("0.1940", where)
                self.assertIn("0.3761", where)
                self.assertIn("0.0521", where)
                self.assertIn("2.3654", where)
                self.assertIn("246", where)
                self.assertIn("104", where)
                self.assertIn("0.2188", where)
                self.assertIn("0.0063", where)
                self.assertIn("15", where)
                self.assertIn("24/24", where)
                self.assertIn("6/6", where)
                self.assertIn("D-188/D-189", where)
                self.assertIn("closed terminally per D-189", where)
                self.assertIn("G-05", where)
                self.assertIn("MV-123", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("no person judged a held-out sentence", where)
            self.assertIn("below agreement bar, no operator page", mv154)
            self.assertIn("test half (29d)/MV-33 (7d) untouched", mv154)
            self.assertIn("definition_below_agreement_bar", readings["MV-154"]["reading"])
            self.assertIn("trigger_operator_page = false", readings["MV-154"]["reading"])
            self.assertIn("test_half (29 docs) & MV-33 (7 docs) untouched", readings["MV-154"]["reading"])
            # MV-123 Step 2 (its audit, PR #1790): frozen D-190/D-172 verdicts always quoted with read_sentences_score_higher=false, G-01/G-04 brief next, and full basis/limits.
            for where in (mv123, readings["MV-123"]["reading"]):
                self.assertIn("0.6082", where)
                self.assertIn("0.0359", where)
                self.assertIn("0.7460 [0.7008, 0.7888]", where)
                self.assertIn("0.2107", where)
                self.assertIn("0.7302", where)
                self.assertIn("0.5408", where)
                self.assertIn("0.0645", where)
                self.assertIn("0.7738–0.9212", where)
                self.assertIn("0.7953", where)
                self.assertIn("0.0988", where)
                self.assertIn("0.1005", where)
                self.assertIn("-0.0690 [-0.1321, +0.0000]", where)
                self.assertIn("+0.0066", where)
                self.assertIn("677", where)
                self.assertIn("no summary reads", where)
                self.assertIn("G-01/G-04", where)
                self.assertIn("$0.00 USD", where)
                self.assertIn("not a gate pass", where)
            self.assertIn("read sentences do not score higher (false)", mv123)
            self.assertIn("read_sentences_score_higher = false", readings["MV-123"]["reading"])
            self.assertIn("ood_teachers_reliable", readings["MV-123"]["reading"])
            self.assertIn("strong_ood_generalization", readings["MV-123"]["reading"])
            self.assertIn("all_7_passing_marks_generalize", readings["MV-123"]["reading"])
            # OOD-07 (its audit, PR #1709): the reading speaks for Gemma's paraphrases only, and Granite's
            # clearly lower recall stands beside it in the same place, with its interval and without a
            # reading, wherever the page says that the cut-off holds.
            for where in (readings["OOD-07"]["tldr"], f'{readings["OOD-07"]["verdict"]} {readings["OOD-07"]["row"]}', readings["OOD-07"]["reading"]):
                self.assertRegex(where, r"cut-off holds, for Gemma’s paraphrases only\b.*\bGranite\b.*\bclearly lower\b")
                self.assertRegex(where, r"\b(?:no|without a) reading\b")
                self.assertRegex(where, r"-0\.048(?:, interval -0\.082 to -0\.013|1 \[-0\.0816, -0\.0126\])")
                self.assertEqual(where.count("holds"), 1)
            for said in ("models wrote the paraphrases, no person judged a pair", "repetition by real writers is not measured", "machine-made: "):
                self.assertIn(said, ood07)
            # BM-06 to BM-09: whose labels, on what text, and how their audits say they may be read
            # (PR #1695, PR #1696, PR #1699, PR #1704). The gain of late chunking never stands without
            # what BM-09 found, neither in the sentence nor in the table.
            for said in (
                "crowd annotators, people outside this project",
                "abstracts of papers, not reports",
                "the share of the five nearest with the same role",
                "no default, flag or gate changed",
            ):
                self.assertIn(said, bm09)
            self.assertIn("nothing is shown about our own roles", bm08)
            # BM-06 to BM-08 refer to the abstracts and labels of BM-09's sentence, which stands before
            # them in every state: the paragraph drops its oldest result first.
            self.assertEqual([item for item in readings if item in ("BM-06", "BM-07", "BM-08", "BM-09")], ["BM-06", "BM-07", "BM-08", "BM-09"])
            for later in (bm06, bm07, bm08):
                self.assertIn("on the same abstracts and labels", later)
                self.assertIn("no default, flag or gate changed", later)
            # BM-08: "keeps the role" never stands without what it leaves open; a gain of a shorter
            # vector has no reading, so no figure of one is on the page; 128 is a candidate only.
            for where in (readings["BM-08"]["tldr"], readings["BM-08"]["row"]):
                self.assertRegex(where, r"keep the role(?: on both: a loss of 0\.03 or more is ruled out, not a smaller one| \(loss under 0\.03 possible\))")
                for figure in ("0.0154", "0.015", "0.0117", "0.012", "0.6483", "0.6446", "0.0063"):
                    self.assertNotRegex(where, rf"(?<![0-9]){re.escape(figure)}(?![0-9])")
            self.assertIn("128 is only a candidate for a smaller index", bm08)
            for where in (readings["BM-07"]["tldr"], readings["BM-07"]["row"], readings["BM-07"]["reading"]):
                gains = re.findall(r"\+?0\.03(?:5|49)\b(.{0,130})", where)
                self.assertEqual(len(gains), 1, where)
                self.assertRegex(gains[0], r"but not at an equal place in the abstract \(BM-09\)")
                self.assertNotIn("may be position", where)
            # One statement about late chunking and examples: the page has what BM-09 found, the gain of BM-07
            # has left it, and it calls nothing undecided.
            self.assertEqual(re.findall(r"\+0\.03(?:5|49)\b", html_text), [])
            self.assertNotIn("undecided", html_text)
            # BM-09: the figure never stands without its interval, and nothing is said of why the gain is gone.
            for where in (readings["BM-09"]["tldr"], readings["BM-09"]["row"], readings["BM-09"]["reading"]):
                self.assertRegex(where, r"-0\.022(?:, interval -0\.031 to -0\.013|4 \[-0\.0310, -0\.0132\])")
                self.assertNotRegex(where, r"\b(?:because|due to|explain|comes? from|came from)\b")
            # BM-02: whose labels, on what text, and what it does not show (its audit, PR #1692). One
            # model did not see every abstract whole, so the page never says that both did.
            for said in (
                "SciFact’s annotators, people outside this project",
                "abstracts, not reports",
                "did not see the end of 166",
                "neither finds the evidence sentence better than plain similarity",
                "nothing is shown about our own pairs",
                "no flag, gate or threshold changed",
            ):
                self.assertIn(said, bm02)
            self.assertNotIn("whole abstract", bm02)
            self.assertIn('<p class="subtitle">LLM-built unless said; 0 expert.</p>', html_text)
            self.assertIn("<caption>Audited.</caption>", html_text)
            # The same page with room for all fifty-four: nothing but the paragraph and the table changes.
            with self._wide(54):
                _res_wide, wide_html = self._build(DOCS, tmp_path / "wide-out")
            wide_newest = html.unescape(self._paragraph(wide_html, "Newest results"))
            self.assertEqual(wide_newest, head_wide + vf09 + ir04 + ly08 + d210 + d208 + d203 + d199 + d198 + d194 + d193 + d191 + mv123 + mv154 + mv153 + mv152 + mv151 + mv150 + mv149 + mv139 + mv148 + mv147 + mv146 + mv145 + mv144 + mv143 + mv142 + mv131 + mv141 + mv135 + mv138 + ood08 + mv137 + mv130 + mv136 + mv134 + ood07 + bm09 + bm08 + bm07 + bm06 + bm02 + three + older_two + ood06 + mv125 + ood05 + ood04 + mv122 + mv120 + mv121 + mv119)
            self.assertEqual(re.findall(r"[^;(]*\bworse\b", bm09 + bm08 + bm07 + bm06), [" neither is shown to be worse"])
            # OOD-04 with its basis and with the reading its D-023 audit fixed (PR #1649, M1, M2):
            # the ranking transfers; the cut-off was refit on public labels, so the transfer-only
            # reading is partial; recap in prose is unmeasured. No bar is typed for it.
            for said in (
                "ROC-AUC 0.99 of the zero-shot NLI score",
                "828 pairs from 40 public documents",
                "the ranking transfers",
                "a working cut-off had to be refit on the public labels",
                "transfer-only reading partial (audit)",
                "recap in prose unmeasured",
            ):
                self.assertIn(said, ood04)
            self.assertNotIn("(bar", readings["OOD-04"]["tldr"])
            # The three newest with the reading their audits fixed (PR #1652, #1658, #1659). OOD-05 says
            # that no model was trained in that run, as its record does, and not "nothing is trained
            # on it yet": a later row trains on the set, and the page would not see it.
            for sentence, sayings in (
                (ood05, ("two reads by one model agree", "not shown correct", "no usable mark labels", "no model trained in this run")),
                (mv125, ("the negatives of MV-115", "and MV-121", "hold", "not FactCG in general (audit)")),
                (ood06, ("not refit", "only paraphrases by the same two models", "not repetitions people write", "recap in prose unmeasured")),
            ):
                for said in sayings:
                    self.assertIn(said, sentence)
            self.assertNotIn("yet", ood05)
            # The frozen verdict name stands nowhere without that reading directly beside it: not
            # on the page, not in the full reading, not in the value the table row is made of.
            for item, name, beside in (
                ("OOD-04", "strong_ood_rd02_generalization", ", cut-off refit: transfer-only reading partial (audit);"),
                ("OOD-05", "topup_gate_passed", ", no project gate;"),
                ("MV-125", "factcg_negatives_hold_in_published_format", ", not FactCG in general (audit);"),
                ("OOD-06", "cutoff_transfers", ", same paraphrasers, prose recap unmeasured;"),
                ("MV-126", "topup_helps_public_without_private_harm", ", clean public sections only, fragile (audit);"),
            ):
                for where in (html_text, wide_html, readings[item]["reading"], readings[item]["verdict"]):
                    tails = re.findall(r"%s(.{0,%d})" % (name, len(beside)), where)
                    gone = where is html_text and item in ("OOD-04", "OOD-05", "MV-125", "OOD-06", "MV-126")  # no longer named on that page
                    self.assertEqual(tails, [] if gone else [beside], f"the frozen verdict name {name} once, with its reading")
            # Identifiers stay in the table: no verdict or arm identifier in any TL;DR paragraph.
            abstract_m = re.search(r'<section class="abstract" data-nonum>(.*?)</section>', html_text, flags=re.DOTALL)
            assert abstract_m is not None
            self.assertIsNone(re.search(r"[a-z0-9]+_[a-z0-9_]+", abstract_m.group(1)))
            # Nothing LLM-built is called validated, confirmed or proven; only G-03 (D-193) and G-04 (D-194) are passed.
            self.assertIsNone(re.search(r"\b(validated|confirmed|proven)\b", html_text, flags=re.IGNORECASE))
            self.assertEqual(abstract_m.group(1).count("passed"), 1)
            self.assertIn("<strong>Next:</strong> 0/12 gates read passed.", abstract_m.group(1))
            self.assertIn('<span class="l">Gates</span><span class="v">0 / 12</span>', html_text)
            # The gate count is said once in the TL;DR and once on its tile, not a third time
            # in the title block.
            self.assertNotIn("<dt>Gates</dt>", html_text)
            # The spend is the DeepSeek line of docs/todo.md, not all cloud spend (MV-132 has its own).
            # What the outside judges cost is counted apart and is said beside it, as that line has it.
            self.assertIn(
                "<dt>DeepSeek</dt><dd>$3.41 / $50.00 USD</dd></div>"
                "<div><dt>Outside judges, counted apart</dt><dd>$1.25 + $4.50 USD</dd></div></dl>",
                html_text,
            )

            # 2) Table 1 keeps one row for each result of the paragraph, with its verdict
            #    identifier and exact figures; the older ones share one row, without intervals.
            #    It names the newest of them (step 8 shows the rule).
            rows = self._table_rows(html_text)
            self.assertNotIn("MV-134", rows)  # it left the page for the three newest
            wide_rows = self._table_rows(wide_html)
            self.assertEqual(
                wide_rows["MV-134"],
                "D-159 | both labels measured, no person judged a label; private: agreed role changed 45/3,736, role target 1,061/6,037;"
                " weak point, mark’s width: yes 36% Gemma, 26% Qwen, 868 differ",
            )
            for item, cells in (
                ("VF-09", f"D-210 / Stage-1 | LLM-built / synthetic browser verification (provisional) (expert_count = 0, $0.00, offline I9, default-OFF I6, not a G-02/G-08 gate verdict) | Stage-1 proposals &amp; hardening ({fx_ratio_str}): UX-01–03/VF-07/EL-02 4/4 Chromium (1440x900/390x844 light/dark, 6 axes, 0 err, 0 px); GE-03/04 live gemma-26b-gguf 2/2 Chromium; VF-08/09 multi-candidate UI; LY-09/11 FastPath.forget_sections, SV-02/CA-01 LMDB/evictions, DS-01 0o600/O_NOFOLLOW; default-OFF I6"),
            ):
                self.assertEqual(rows[item], cells)
                self.assertEqual(wide_rows[item], cells)
            for item, cells in (
                ("IR-04", f"D-210 / Stage-1 | LLM-built / synthetic 100k-word scale verification (provisional) (expert_count = 0, $0.00, offline I9, not a gate verdict) | Stage-1 Workbench {fx_ratio_str} (+10 rows: RD-03/LY-04–07/CE-03/LY-10–11/LY-09/IR-04); IR-04 live HTTP 100k RTX 3090 bf16 p50 61.50 / p95 74.23 / max 84.39 ms (&lt; 100 ms PASS); RD-03/LY-04/CE-03/LY-09 4/4 Chromium (1440x900/390x844 light/dark, 0 err, 0 px overflow)"),
                ("LY-08", f"D-210 / Stage-1 | LLM-built / synthetic browser verification (provisional) (expert_count = 0, $0.00, offline I9, not a gate verdict) | Stage-1 Workbench {fx_ratio_str} (+14 rows: AP-02/IA-05/IN-05/LG-03–05/BH-05/RE-03/OV-02/IN-02–04/UX-05/LY-08); LY-08 4/4 &amp; UX-05 4/4 Chromium (1440x900/390x844 light/dark, 0 err, 0 px overflow)"),
                ("D-210", f"D-209–D-210 | LLM-built / public-OOD provisional (expert_count = 0, $0.00, offline I9, not a gate verdict) | D-209 NVIDIA RTX A2000 12GB (gpu.a2000:6GB, 5 OOD docs): alloc 4,771.54 / res 5,248.00 MiB (&lt;=5,500 MB), 0 errors, cache-hit p50 31.45–32.24 ms; D-210 Stage-1 Workbench {fx_ratio_str} (+9 rows: ED-04/ED-05/AP-03/AP-04/AP-05/OV-01/OV-04/IN-01/LY-01), backlog intact, pilots deferred"),
                ("D-208", "D-204–D-208 | LLM-built/synth prov (0 expert, $0.00), flags off (I6) | D-201/D-204 5,664s/80d κ 0.6505, gpt-oss-120b 0/4→gemma_fallback; D-206 HF (40d/3,360s): Role κ 0.7946, F1 0.8087, ECE 0.0183, Cov 56.90%@Err 4.08%, MinM 0.6996, ONNX 100.00% (INT8 69.75% excl), bf16 33.51/42.69 ms (822 MB); D-205–D-208 PDF demo (163s/6p, Legend); Wave 1 100k 74.42/92.23/99.45 ms (2,978.24 MB, 0.0934 ms), stw.signal/v2, DE-06 4/4"),
                ("D-203", "D-200–D-203 | LLM-built/synth prov (0 expert, $0.00), flags off (I6) | LY-01 8-mark 16.59×–24.66× (26.64→1.61/65.50→3.04/138.73→5.63 ms, &lt;100 ms e2e 53.18/97.74 ms synth); D-200 &lt;=3 lanes, Stage-1 UI, D-199 v3 (30p/22d diff-review/1); D-201/D-202 P0 HF (2026-12-28, 0 priv): Apache-2.0 48/48 (0.5326/0.5320&lt;0.55)→gemma_fallback+NOTICE; D-203 embed-write-demo (42/40s, tau 0.7302, T 1.7188, 0 priv)"),
                ("D-199", "D-199/D-192/DS-03 | LLM-built/synth prov (0 expert, $0.00), flags off (I6) | D-199 side-by-side full-segment layout (no fork, d192-consistency-r313-v3); D-192 5-layer synth (63.76/88.73 ms &lt;100 ms, source_coverage 4.95×→2.62 ms) + gemma-26b-gguf 160/160 OOD paraphrases (NLI AUROC 0.9971/F1 0.9783 cross-doc, 0.9934/0.9655 sec-drop); batched --enable-nli 23.62× (3323.28→140.71 ms, p95 146.11 ms, 3082.38 MiB, 17 sigs); DS-03 NumPy 50.95×/32.80× (move F1 0.4369→0.4787, 0.33 ms) &amp; 8-mark ONNX (40 OOD/7,581s: 7/8 MLP, hedged 0.0339→0.5138, comp 0.2894→0.5666, 1.83/2.14 ms &lt;5 ms)"),
                ("D-198", "D-197/D-198 | prov ($0.00), G-04 opt-in/G-01 off (I6) | DS-03/04/PT-05 (40 pub OOD/7,581s, LLM-built $0.00) mlp 0.4369 vs 0.3659, ONNX 0.35/0.39ms, drift -0.0132; PT-03 lr +0.0149/mlp +0.0020; EX-01/02 128d PCA (91b, 8.0x, p95 19.62/53.20ms, 0 leaks); LY-01 61.79/69.72ms synth+#paired-signals-panel; D-197 objective labels; D-198 paired together"),
                ("D-194", "G-04 | passed (D-194/D-191A), 0/6 flags (I6) | move cautious (0.2107, 0.0645@tau=0.7302/T=1.7188, cov 0.5408); 7M (0.0178–0.0681), states_own_conclusion (0.0988@0.50), objective redundancy (0.0236, bal 0.9635@5.5625, G-04.5 touchpoint, RD-02 retired) show_provisional; G-05 parked (D-195)→DS-03/04/PT/LY/D-192; D-196 plain gq + scripts/llm_unload.py"),
                ("D-193", "G-03 | passed (D-193), 0/6 flags (I6) | BGE-M3 1024d + 128d PCA (EX-01, BM-08 +0.0117/+0.0014, MV-137 +0.0101/+0.0024); drops alts/prefix/late/ZCA/ABTT; 0.1987s warm/1.7067s 1st (18.9955s cold/17.29s load accepted, 2208.62MB); crowd+LLM+synth; G-04.5/G-05.3 await marks"),
                ("D-191", "D-191/D-192 | 0/12 gates, unwired (I6), prov/synth | burning mode (D-192 queued); G-04 runner + G-04.5 50-flag page (check/marks); G-03 runner + BGE-M3 0.1987s/18.9955s (2208.62MB, G-03.6); G-05 runner + G-05.3 20-flag page + read-answers (check/marks); DS-03/04 scheduler; LY-01/PT-05 1540.03MB 35.65/6.52ms (synth)"),
                ("MV-123", "D-190/D-172 | ood_teachers_reliable; strong_ood_generalization; all_7_passing_marks_generalize (read_sentences_score_higher=false); 29 priv/603s/2,074 sent (97.35% cov, $0.00); read_higher=false (model -0.0690 [-0.1321, +0.0000], reader +0.0066); readers κ=0.6082 (out 0.0359); role κ=0.7460 [0.7008, 0.7888], err=0.2107, τ=0.7302 cov=0.5408/err=0.0645; 7M 0.7738–0.9212, concl 0.7953 (0.0988/0.1005); next: G-01/G-04 brief ([A→H])"),
                ("MV-154", "D-188/D-189 | definition_below_agreement_bar (trigger_operator_page=false); 40 pub (3,360s: 30 arXiv 2,520 + 10 Gut 840, local 3090s, $0.00); valid (0 rep), 24/24 (6/6 polemic); κ 0.3819→0.5280 (Δ +0.1462 [+0.0713, +0.2216]; arXiv 0.4295→0.5335, Gut 0.1940→0.3761); yes-rate 0.0521, ratio 2.3654 (246/104); beside 21/96=0.2188, all=0.0063, docs=15; closed per D-189 (no page) → awaits G-05 brief ([A→H]) + MV-123 test_half"),
                ("MV-153", "D-187 | missing_move_insufficient_for_g05; d161_moves_add_beyond_topic; 24d/295s→40 pub/249s (1,120+872, CPU, $0.00); OOD cooc P=0.9000/R=0.1366/FF=0.4250, +marks P=0.8966/R=0.1393/FF=0.4500, hyb P=0.8929/R=0.1339/FF=0.4500 (FF@R50 1.7000–3.1750); Task B Δ_AUC +0.1240 [+0.0806, +0.1682] (+marks), +0.1147 [+0.0758, +0.1542] (hyb); next: G-05 brief ([A→H]) + MV-154 (D-188/D-189)"),
                ("MV-152", "D-186 | comp_xenc_insufficient_close_synthetic_placement; 24d/5f→40 pub (181+181s, 724+724 top-4, 0 LLM, $0.00); OOF st tau=2.96875 (R=0.1204/P=0.4107/PR=0.3614/ROC=0.7248), hyb C=0.1/tau=0.5568 (TP=1/R=0.0052/P=1.0000/PR=0.4198/ROC=0.7565); OOD st 20 (TP=5/FP=7+8, R=0.0276/P=0.2500/FF=0.1750, ΔR=-0.2486, PR=0.3482/ROC=0.6975), hyb 0 (R=0.0000/P=null, ΔR=-0.2762, ΔPR=+0.0339 [0.0007,0.0745], PR=0.4069/ROC=0.7582), 468/2,340ms (46.1×); closes placement→MV-153/D-187 + G-05 brief"),
                ("MV-151", "D-185 | xenc_insufficient_for_g05; 24d/5-fold → 40 pub (181+181s, 5,868s/arm, 0 LLM, $0.00); OOF fallback tau 1.0 (TP 1/FP 1, PR 0.1765, ROC 0.7497); OOD both arms 0 flagged (R 0.0000, P null, ΔR -0.2762 vs MV-149, ΔPR -0.0263 vs MV-148 on 1,657 Part B); desc PR 0.1052, ROC 0.7504, 11.5×–57.3× faster; next: MV-152/D-186 → MV-153 + G-05 brief"),
                ("MV-150", "D-184 | neither_verifier_valid; not_measured; 40 pub (181+181s, 408/reader, $0.00); 4/5, parse qwen 347/362=0.9586, gemma 328/362=0.9061; desc qwen R 0.1934 [0.1402, 0.2515] P 0.8537 FF 0.0250 ΔR -0.0829 [-0.1374, -0.0312]; gemma R 0.2928 P 0.4862 FF 0.8250; cons R 0.1602 P 0.9355; closes 26B–27B line (next: MV-151/D-185)"),
                ("MV-149", "D-183 | both_verifiers_valid; graded_two_layer_insufficient_for_g05; 40 pub (181+181s, 1,494/reader, $0.00); 5/5; qwen_ge6 R 0.2762 [0.2043, 0.3543] P 0.8065 [0.6956, 0.9104] FF 0.0750 [0.0000, 0.1500] PR 0.6149 ROC 0.7891 ΔR +0.0442 [-0.0166, 0.1029]; gemma_ge6 R 0.3591 P 0.3963 FF 1.2750; mean_oof PR 0.6371 ROC 0.8099 P 0.7966 R 0.2597; desc top4 147/181=81.22%, qwen 90 at 0"),
                ("MV-139", "D-167/D-168 | MV-140 closed without a run; 28/30 yes/no (11y/17n/2u, 0 notes, crit: no; 1 person, chosen sample, $0.00); agreed 10/11 (0.9091); differ Gemma 8/17 (0.4706), Qwen 9/17 (0.5294) vs ≥13/17; state_limitation_or_caveat stays sole limitation label"),
                ("MV-148", "D-182 | partial_local_coherence_gain; proposer_still_insufficient; 24d/191s CV, 40d/181s OOD ($0.00, CPU); CV Δ_pr +0.0767 [+0.0353, +0.1180] (0.2072→0.2839), OOD Δ_pr -0.0119 [-0.0583, +0.0340], Δ_top2 +0.0110 [-0.0351, +0.0578] (97/181=0.5359); P@R50 0.2103/0.3463, FF 13.4583/3.3500; desc top3 0.6906, top4 0.8122"),
                ("MV-147", "D-181 | both_verifiers_valid; two_layer_insufficient_for_g05; 40 pub (181+181s, 770/reader, $0.00); 5/5 (100%); qwen_top2 TP=42/FP=3+7 P 0.8077 [0.7000, 0.9216] R 0.2320 [0.1667, 0.2971] FF 0.0750 [0.0000, 0.1750]; gemma_top2 P 0.5063 R 0.2210 FF 0.4750; cons_top2 P 0.8857 R 0.1713 FF 0.0500; ceil top1 0.4033/top2 0.5470, cond qwen 43/99=0.4343/gemma 40/99=0.4040"),
                ("MV-146", "D-180 | neither_reader_valid; not_measured; 40 pub (181+181s, 408/reader, $0.00); 4/5, syn 11/16=0.6875/13/16=0.8125; invalid: qwen TP=27/FP=0 P 1.0000 R 0.1492 [0.0924, 0.2065] FF 0.0000; gemma TP=29/FP=31+31 P 0.3187 R 0.1602 [0.1092, 0.2197] FF 0.7750; cons TP=16/FP=0 P 1.0000 R 0.0884"),
                ("MV-145", "D-179 | centering_improves_flagging; fast_oof_improves_flagging; fast_insufficient_for_funnel; centered-raw PR +0.0821 [+0.0593, +0.1151]/+0.1356 [+0.0982, +0.1819], f@20% +0.0524/+0.2320; fast OOF PR +0.0513/+0.1001, f@20% +0.1204/+0.0442; misses G-05 (P@R50 0.2535/0.3745, FF/doc 11.04/3.68, f@20% 0.6492/0.5525; $0.00)"),
                ("MV-144", "D-178 | centering_improves_placement; pca128_inconclusive; partial_hybrid_gain; centered-raw +0.0573 [+0.0449, +0.0699]/+0.0109 Disc, +0.1124 [+0.0880, +0.1338]/+0.0468 Pub; pca128 -0.0161/-0.0115 (pca256 0.8247/0.6980); hybrid intr +0.0093 [+0.0015, +0.0251] Disc, no harm ($0.00)"),
                ("MV-143", "D-177 | no_clear_mark_gain; no_gain_over_bge; bge_holds_and_transfers; marks Δ CIs cross 0; hybrid +0.0055 [-0.0008, +0.0125] Disc, +0.0311 [+0.0166, +0.0450] Pub; BGE 0.7715/0.7433 Disc, 0.5883/0.6724 Pub (centered 0.8288/0.7580, 0.7007/0.7063; $0.00)"),
                ("MV-142", "D-176 | placement_holds_and_transfers; student_preserves_structure; stickiness_or_position_only; Disc (24d, 191s) home 0.6273 / intr 0.6036, Pub (40d, 181s) 0.6102 / 0.6367 (all lo CI above 0.55); transfer r 0.9571/0.9407 trans, 0.9894/0.9542 pos; teacher Δ_nonself +0.0366/+0.0636, Δ_pos crosses 0 ($0.00)"),
                ("MV-131", "D-175 | judge_not_admitted; closes MV-131; D-174 local 4/4, safe (5.9%/3.0%), Sonnet synthetic 13/16 (81.25%) fail, repeat 28/29 (96.6%), 0/207 ($0.26)"),
                ("MV-135", "D-159 | bundle ready; role -0.0000/+0.0020, conclusion 0.8162/0.8339, tau 0.7302"),
                ("MV-141", "D-171 | no_collapse_detected; kappa 0.7233, concl 0.8817, 8M 0.8077–0.9263, E 0.0781 [0.0619, 0.0952]"),
                ("MV-138", "D-166 | promise does not carry over; E 0.1339 [0.1192, 0.1493], tau 0.7302"),
                ("MV-136", "D-162 | mark dropped; kappa 0.4179, bar ≥ 0.60"),
                ("MV-130", "D-163 | no shared definition; kappa 0.2261 section, 0.3763 paragraph, bar ≥ 0.60"),
                ("MV-137", "D-166 | first 128 components; macro-F1 +0.0101 [-0.0161, 0.0381], P@5 +0.0024 [-0.0028, 0.0078]"),
                ("OOD-08", "D-164 | no gain shown; 0.9615 vs 0.9635, -0.0021 [-0.0146, 0.0115]"),
            ):
                self.assertEqual(wide_rows[item], cells)
            self.assertEqual(
                wide_rows["OOD-07"],
                "D-118 | the cut-off holds, for Gemma’s paraphrases only; recall 0.9375, -0.01875 [-0.0500, 0.0125] vs Qwen;"
                " Granite clearly lower, no reading: 0.9079, -0.0481 [-0.0816, -0.0126]",
            )
            # What is left of a result on the page once its sentence is gone says whose labels or votes it rests on.
            # BM-09's names its metric too (finding 2 of the review of PR #1716).
            self.assertEqual(
                wide_rows["BM-09"],
                "D-160 | outside crowd labels, public abstracts; late chunking, P@5, same fifth of the abstract: no better,"
                " 0.5397 vs 0.5621, -0.0224 [-0.0310, -0.0132]",
            )
            # In the row that older results share they stand without their intervals.
            older_rows = {item: re.sub(r" \[[^\]]*\]", "", wide_rows[item]) for item in ("BM-09", "OOD-07", "MV-134", "MV-136", "MV-130", "MV-137", "OOD-08", "MV-138", "MV-135", "MV-141", "MV-131", "MV-142", "MV-143", "MV-144", "MV-145", "MV-146", "MV-147", "MV-148", "MV-139", "MV-149", "MV-150", "MV-151", "MV-152", "MV-153", "MV-154", "MV-123", "D-191", "D-193", "D-194", "D-198", "D-199", "D-203", "D-208", "D-210", "LY-08", "IR-04")}
            # The page before BM-06 to VF-09: MV-132's part of the shared row says whose votes follow.
            before = [r for item, r in readings.items() if item not in ("BM-06", "BM-07", "BM-08", "BM-09", "OOD-07", "MV-134", "MV-136", "MV-130", "MV-137", "OOD-08", "MV-138", "MV-135", "MV-141", "MV-131", "MV-142", "MV-143", "MV-144", "MV-145", "MV-146", "MV-147", "MV-148", "MV-139", "MV-149", "MV-150", "MV-151", "MV-152", "MV-153", "MV-154", "MV-123", "D-191", "D-193", "D-194", "D-198", "D-199", "D-203", "D-208", "D-210", "LY-08", "IR-04", "VF-09")]
            with mock.patch.object(build_dev_log, "_OLDER_NAMED", 1), mock.patch.object(build_dev_log, "_TLDR_NEWEST", 2):
                before_rows = self._table_rows(
                    build_dev_log.render_html(
                        build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md"),
                        build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100),
                        before,
                    )
                )
            self.assertEqual(
                before_rows["MV-132"],
                "D-138 | outside judges: decides nothing; rewrite C−P +0.045; Qwen 20, Gemma 8 of 40",
            )
            # Room for the newest: the typed rows of overtaken base-size runs and of the rescue runs
            # left the table. What stays are the runs the trajectory needs, then the parsed rows.
            self.assertEqual(
                list(rows),
                ["MV-78", "MV-84", "OOD-01"]
                + ["VF-09"],
            )
            # The label of the shared row stays narrow as results join it (a phone shows the table
            # in a box that scrolls sideways; a longer first column pushes every result further
            # out): the family is said once, and three or more rows in a row by number are a
            # range, as the older typed rows above write them.
            for items, label in (
                (["MV-117"], "MV-117"),
                (["MV-117", "MV-118"], "MV-117/118"),
                (["MV-117", "MV-118", "MV-119"], "MV-117–119"),
                (["MV-117", "MV-118", "MV-119", "MV-121"], "MV-117–119/121"),
                (["MV-117", "MV-118", "MV-119", "MV-121", "MV-120"], "MV-117–119/121/120"),
                (["MV-117", "MV-118", "MV-119", "MV-120", "MV-121", "MV-122"], "MV-117–122"),
                (["MV-121", "MV-122", "OOD-04"], "MV-121/122/OOD-04"),
                (["OOD-04", "OOD-05", "OOD-06", "MV-126", "MV-127"], "OOD-04–06/MV-126/127"),
                (["MV-132", "MV-133", "BM-02"], "MV-132/133/BM-02"),
                (["BM-02", "BM-06", "BM-07", "BM-08", "BM-09"], "BM-02/06–09"),
                # Finding 1 of the review of PR #1664: a bare number belongs to the row before it.
                (["OOD-05", "MV-125", "OOD-06"], "OOD-05/MV-125/OOD-06"),
                (["MV-125", "OOD-06", "MV-126", "MV-127", "MV-128"], "MV-125/OOD-06/MV-126–128"),
                (["MV-119", "MV-120", "MV-121", "MV-123", "MV-124", "MV-125"], "MV-119–121/123–125"),
            ):
                self.assertEqual(build_dev_log._shared_label(items), label, items)
            self.assertEqual(
                wide_rows["MV-117/118"],
                "RD-02/G-07.3 | clears_rd02_bar_cross_model 0.9924;"
                " fast_sec_clears_ablation_and_len_ctrl_bar 0.8146 B1 14.4583→8.8333FF",
            )
            self.assertEqual(wide_rows["MV-119"], "G-07.2 | no_gain_over_mv110_and_mv112 0.6773 [0.6167, 0.7476] vs 0.6863/0.6930")
            self.assertEqual(wide_rows["MV-121"], "G-05 | no_gain_over_mv108_and_mv111 P@R50 0.7834 1.4167FF hit 0.3768")
            self.assertEqual(
                wide_rows["MV-120"],
                "G-06 | qwen_transfers_cross_family 0.8530 [0.8179, 0.8851]; corpus_ff_volume_too_high 150.3125FF",
            )
            self.assertEqual(wide_rows["MV-122"], "D-119 | production_bundle_ready 6,037s")
            self.assertEqual(
                wide_rows["OOD-04"],
                "D-118 | strong_ood_rd02_generalization, cut-off refit: transfer-only reading partial (audit);"
                " 0.9889 [0.9832, 0.9941]",
            )
            self.assertEqual(
                list(wide_rows)[-55:],
                ["MV-117/118", "MV-119", "MV-121", "MV-120", "MV-122", "OOD-04", "OOD-05", "MV-125", "OOD-06"]
                + ["MV-126", "MV-128", "MV-127", "MV-132", "MV-133", "BM-02", "BM-06", "BM-07", "BM-08", "BM-09", "OOD-07", "MV-134", "MV-136", "MV-130", "MV-137", "OOD-08", "MV-138", "MV-135", "MV-141", "MV-131", "MV-142", "MV-143", "MV-144", "MV-145", "MV-146", "MV-147", "MV-148", "MV-139", "MV-149", "MV-150", "MV-151", "MV-152", "MV-153", "MV-154", "MV-123", "D-191", "D-193", "D-194", "D-198", "D-199", "D-203", "D-208", "D-210", "LY-08", "IR-04", "VF-09"],
            )
            self.assertEqual(wide_rows["OOD-05"], "D-119 | topup_gate_passed, no project gate; 639/837 roles, no marks")
            self.assertEqual(
                wide_rows["MV-125"],
                "G-07.2/G-05 | factcg_negatives_hold_in_published_format, not FactCG in general (audit);"
                " MV-115 Recall@5 0.1210 vs chance 0.1133 (auditor, post hoc)",
            )
            self.assertEqual(
                wide_rows["OOD-06"], "D-118 | cutoff_transfers, same paraphrasers, prose recap unmeasured; 0.9563/0.9259/0.9708"
            )
            self.assertEqual(
                wide_rows["MV-126"],
                "D-119 | topup_helps_public_without_private_harm, clean public sections only, fragile (audit);"
                " +0.0357 [+0.0049, +0.0720]; marks_harmed -0.1220",
            )
            self.assertEqual(wide_rows["MV-128"], "D-135 | mark for the author’s own conclusion: candidate when read; 0.6419 [0.5931, 0.6851], papers 0.552")
            self.assertEqual(
                wide_rows["MV-127"], "D-132 | wording M kept, not shown to agree better; 0.628 vs 0.627, +0.002 [-0.016, +0.021]"
            )
            self.assertEqual(wide_rows["MV-132"], "D-138 | outside judges: decides nothing; rewrite C−P +0.045 [-0.023, +0.112]; Qwen 20, Gemma 8 of 40")
            self.assertEqual(wide_rows["MV-133"], "D-147 | Claude judge: decides nothing; repeat 57/60; sides with Qwen 24, Gemma 10 of 40")
            self.assertEqual(
                wide_rows["BM-02"],
                "D-155 | outside annotators’ labels, public abstracts; two checkers tell supported claims apart, AUC 0.8893/0.8785;"
                " evidence sentence no better than similarity, +0.0050/-0.0067",
            )
            self.assertEqual(
                wide_rows["BM-07"],
                "D-157 | outside crowd labels, public abstracts; prefix no better: roles -0.0406, examples -0.0004;"
                " late chunking: roles +0.0061, no better; examples +0.0349, better, but not at an equal place in the abstract (BM-09)",
            )
            self.assertEqual(
                wide_rows["BM-08"],
                "D-158 | outside crowd labels, public abstracts; whitening/top two directions removed, no better: roles -0.0163/-0.0129,"
                " examples -0.0674/-0.0201; first 512/256/128 components keep the role (loss under 0.03 possible)",
            )
            self.assertEqual(
                wide_rows["BM-06"],
                "D-156 | outside crowd labels, public abstracts; two newer embedding models no better than BGE-M3:"
                " roles -0.0172/-0.0018, examples -0.0304/-0.0301",
            )
            # Whose labels they are is said once for both, and only where the results before have the same.
            with mock.patch.object(build_dev_log, "_OLDER_NAMED", 20):
                six_older = build_dev_log.render_html(
                    build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md"),
                    build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100),
                    list(readings.values()),
                )
            self.assertEqual(
                self._table_rows(six_older)["MV-147/148/139/149–154/123/D-191/193/194/198/199/203/208/210/LY-08/IR-04"],
                "D-181/D-182/D-167/D-168/D-183/D-184/D-185/D-186/D-187/D-188/D-189/D-190/D-172/D-191/D-192/G-03/G-04/D-197/D-198/D-199/D-192/DS-03/D-200–D-203/D-204–D-208/D-209–D-210/D-210 / Stage-1/D-210 / Stage-1 | "
                + "; ".join(older_rows[item].split(" | ", 1)[1] for item in ("MV-147", "MV-148", "MV-139", "MV-149", "MV-150", "MV-151", "MV-152", "MV-153", "MV-154", "MV-123", "D-191", "D-193", "D-194", "D-198", "D-199"))
                + "; "
                + older_rows["D-203"].split(" | ", 2)[2]
                + "; "
                + older_rows["D-208"].split(" | ", 2)[2]
                + "; "
                + older_rows["D-210"].split(" | ", 1)[1]
                + "; "
                + older_rows["LY-08"].split(" | ", 1)[1]
                + "; "
                + older_rows["IR-04"].split(" | ", 1)[1],
            )
            self.assertNotIn("n/a", html_text)
            self.assertNotIn("Step 1 blind freezes in progress", html_text)

            # 3) Finding 2 of the review of PR #1647: no figure reads backwards. Every bar on the
            #    page carries the side that counts as reached, taken from the record's own rule,
            #    and a missed bar is said as missed, never as "below" or "above".
            self.assertEqual(re.findall(r"\((?:each )?bar (?![≥≤] [0-9.]+[);])", html_text + wide_html), [])
            self.assertEqual(len(re.findall(r"\((?:each )?bar [≥≤] [0-9.]+\)", newest)), 0)
            self.assertEqual(len(re.findall(r"\((?:each )?bar [≥≤] [0-9.]+\)", wide_newest)), 7)
            for outcome in (*build_dev_log._BAR_OUTCOME.values(), *build_dev_log._TWO_BAR_OUTCOME.values()):
                self.assertIsNone(re.search(r"\b(below|above|under|over)\b", outcome), outcome)
            self.assertNotIn("below its bar", html_text + wide_html)
            self.assertIn("1.42 false flags per document (bar ≤ 1.0), 5,208 items; negative, bar missed.", wide_newest)
            # The direction of every metric of the catalog that is shown with a bar.
            self.assertEqual(readings["MV-117"]["tldr"], "ROC-AUC 0.99 (bar ≥ 0.85), 523 sentence pairs")
            self.assertTrue(readings["MV-118"]["tldr"].startswith("ROC-AUC 0.81 (bar ≥ 0.65), 250 paragraphs; "))
            self.assertIn("Recall@5 0.68 (bar ≥ 0.80)", readings["MV-119"]["tldr"])
            self.assertIn("false flags per document (bar ≤ 1.0)", readings["MV-121"]["tldr"])
            self.assertIn("ROC-AUC 0.85 (bar ≥ 0.75)", readings["MV-120"]["tldr"])
            self.assertIn("false flags per document (bar ≤ 5.0)", readings["MV-120"]["tldr"])
            self.assertNotIn("bar", readings["MV-122"]["tldr"])
            self.assertIn("(each bar ≥ 0.80)", readings["OOD-06"]["tldr"])
            # The side follows the record: a rule turned round in a copy turns the sign on the page.
            turned_repo = _copy_fixture(tmp_path / "turned")
            self._mutate(
                turned_repo,
                self._MV121_REL,
                (("`unperturbed_ff_per_doc_at_r50 <= 1.0`", "`unperturbed_ff_per_doc_at_r50 >= 1.0`"),),
            )
            with self._wide(53):
                _res_turned, turned_html = self._build(turned_repo, tmp_path / "turned-out")
            self.assertIn("1.42 false flags per document (bar ≥ 1.0)", self._paragraph(turned_html, "Newest results"))

            # 4) Mutated copies of the newest records: every shown value and every outcome follows
            #    the record, rounded half-up in exact decimal arithmetic. Shown with room for twenty-four.
            mutated_repo = _copy_fixture(tmp_path / "mutated")
            self._mutate(
                mutated_repo,
                self._MV117_REL,
                (
                    ("clears_rd02_bar_cross_model", "partial_signal_below_bar"),
                    ("`0.9924` [`0.9837`, `0.9984`]", "`0.7811` [`0.7402`, `0.8177`]"),
                    ("`523` scored pairs", "`611` scored pairs"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV118_REL,
                (
                    ("0.8146 `[0.7092, 0.8908]`", "0.8411 `[0.7305, 0.9012]`"),
                    ("8.8333 `[3.4156, 15.7500]`", "7.1250 `[2.9167, 12.0417]`"),
                    ("| 14.4583 |", "| 13.2050 |"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV119_REL,
                (
                    (
                        "| `g07_2_ctx40_rescue_bar_verdict` | **`no_gain_over_mv110_and_mv112`** | Max primary `Recall@5 = 0.6773` `[0.6167, 0.7476]`",
                        "| `g07_2_ctx40_rescue_bar_verdict` | **`rescues_g07_2_bar`** | Max primary `Recall@5 = 0.8350` `[0.7811, 0.8802]`",
                    ),
                    ("`mv110_two_layer_evprior_qwen38_oof` (`0.6863`;", "`mv110_two_layer_evprior_qwen38_oof` (`0.6555`;"),
                    ("`250` `all_eligible` grounded claim+evidence paragraphs", "`275` `all_eligible` grounded claim+evidence paragraphs"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV121_REL,
                (
                    ("| `mv121_placement_g05_rescue_verdict` | **`no_gain_over_mv108_and_mv111`**", "| `mv121_placement_g05_rescue_verdict` | **`clears_g05_placement_bar`**"),
                    (
                        "`precision_at_r50 = 0.7834`, `recall_at_r50 = 0.5000`, `unperturbed_ff_per_doc_at_r50 = 1.4167`",
                        "`precision_at_r50 = 0.7455`, `recall_at_r50 = 0.5125`, `unperturbed_ff_per_doc_at_r50 = 0.9150`",
                    ),
                    ("`78 / 207 = 0.3768`", "`91 / 207 = 0.4396`"),
                    ("placement denominator of `5,208` items", "placement denominator of `5,301` items"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV120_REL,
                (
                    ("**`qwen_transfers_cross_family`**", "**`partial_cross_family_transfer`**"),
                    ("**`corpus_ff_volume_too_high`**", "**`actionable_corpus_ff_volume`**"),
                    ("`roc_auc = 0.8530` `[0.8179, 0.8851]`", "`roc_auc = 0.6912` `[0.6400, 0.7388]`"),
                    ("`roc_auc = 0.8530`, `ci_lo = 0.8179`", "`roc_auc = 0.6912`, `ci_lo = 0.6400`"),
                    (
                        "`unperturbed_ff_per_doc_at_p050 = 150.3125`, `recall_at_5ff_per_doc = 0.2128`",
                        "`unperturbed_ff_per_doc_at_p050 = 4.2500`, `recall_at_5ff_per_doc = 0.5531`",
                    ),
                    ("fails the same conditions (`122.6667`, `0.2683`,", "fails the same conditions (`3.9167`, `0.6190`,"),
                    ("`459` `n_both_valid` source sentences", "`471` `n_both_valid` source sentences"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV122_REL,
                (
                    ("| `production_bundle_verdict` | `production_bundle_ready` |", "| `production_bundle_verdict` | `production_bundle_not_ready` |"),
                    ("353 units, 6,037 labelled sentences.", "353 units, 6,112 labelled sentences."),
                    ("There are only 53 agreed positives.", "There are only 61 agreed positives."),
                ),
            )
            # OOD-04 as a record whose bar was missed: the outcome follows the verdict, the figures
            # follow the record, and the reading of a reached bar is not said of it.
            self._mutate(
                mutated_repo,
                self._OOD04_REL,
                (
                    ("| `ood_rd02_generalization_verdict` | **`strong_ood_rd02_generalization`** |", "| `ood_rd02_generalization_verdict` | **`partial_ood_rd02_signal`** |"),
                    (
                        "on `828` pooled pairs from `40` public documents it ranks planted repetitions above recap and topical-overlap pairs with `repetition_roc_auc = 0.988931` (95 % interval `0.983241` to `0.994060`",
                        "on `811` pooled pairs from `38` public documents it ranks planted repetitions above recap and topical-overlap pairs with `repetition_roc_auc = 0.744950` (95 % interval `0.701249` to `0.790051`",
                    ),
                    ("has `828` rows: `480` planted", "has `811` rows: `463` planted"),
                    ("so the ranking did not weaken on public text", "so the ranking weakened on public text"),
                    ("no arm clears it with zero fitting on public labels", "no arm clears it"),
                ),
            )
            # The three newest as records with the other outcome of their bar axis and other figures.
            self._mutate(
                mutated_repo,
                self._OOD05_REL,
                (
                    ("\ntopup_gate_verdict = topup_gate_passed\n", "\ntopup_gate_verdict = topup_gate_failed\n"),
                    ("`639` of `837` candidates were kept", "`301` of `841` candidates were kept"),
                    ("`263` whole sections from `39` documents", "`144` whole sections from `37` documents"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV125_REL,
                (
                    ("**`factcg_negatives_hold_in_published_format`**", "**`factcg_negatives_change_in_published_format`**"),
                    ("FactCG alone rises from 0.0687 to 0.1210 `Recall@5`", "FactCG alone rises from 0.0687 to 0.1350 `Recall@5`"),
                    ("the same pools give `Recall@5` `0.1133`", "the same pools give `Recall@5` `0.1249`"),
                    ("**MV-115:** `250` grounded", "**MV-115:** `260` grounded"),
                    ("**MV-121:** `5,208` placement", "**MV-121:** `5,310` placement"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._OOD06_REL,
                (
                    ("all `40` documents) | **`cutoff_transfers`** |", "all `40` documents) | **`cutoff_transfers_in_part`** |"),
                    ("**`0.9563`** (`459` of `480`)", "**`0.9021`** (`433` of `480`)"),
                    ("**`0.9259`** (`100` of `108`)", "**`0.7315`** (`79` of `108`)"),
                    ("**`0.9708`** (`233` of `240`)", "**`0.8875`** (`213` of `240`)"),
                ),
            )
            # The four newest: their figures follow their records. Their ends do not move here, because
            # the page has words for one end each and another one stops the build (the next test).
            self._mutate(
                mutated_repo,
                self._MV126_REL,
                (
                    ("| +0.0357 | [+0.0049, +0.0720] |", "| +0.0412 | [+0.0101, +0.0834] |"),
                    ("| `public_all_context_exposed` | 2,171 |", "| `public_all_context_exposed` | 2,200 |"),
                    ("| -0.1220 | [-0.1871, -0.0666] |", "| -0.1480 | [-0.2011, -0.0702] |"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV128_REL,
                (
                    ("| `states_own_conclusion` | pooled | 2614 | 0.6419 | 0.5931 to 0.6851 |", "| `states_own_conclusion` | pooled | 2601 | 0.6210 | 0.5710 to 0.6700 |"),
                    ("On the arXiv papers alone kappa is 0.552, below", "On the arXiv papers alone kappa is 0.533, below"),
                    ("Gemma does on 909 of", "Gemma does on 911 of"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV127_REL,
                (
                    (
                        "| all (2612) | 0.627 (0.597 to 0.657) | 0.628 (0.592 to 0.662) |",
                        "| all (2599) | 0.611 (0.597 to 0.657) | 0.613 (0.592 to 0.662) |",
                    ),
                    ("0.557 (0.501 to 0.610) weak", "0.534 (0.501 to 0.610) weak"),
                    ("`pass`: at least 0.60 with its lower end", "`pass`: at least 0.62 with its lower end"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV132_REL,
                (
                    ("side with Qwen more often:** 20 of 40 sentences, against 8 for Gemma", "side with Qwen more often:** 21 of 44 sentences, against 9 for Gemma"),
                    ("it was 12 and 5 of the same 40", "it was 13 and 6 of the same 44"),
                    ("Use one: 200 public sentences", "Use one: 210 public sentences"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV133_REL,
                (
                    ("In the repeat check 57 of 60 votes were equal", "In the repeat check 58 of 61 votes were equal"),
                    ("sides with Qwen more often:** 24 of 40 sentences, against 10 for Gemma", "sides with Qwen more often:** 25 of 44 sentences, against 12 for Gemma"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._MV133_ADMISSION_REL,
                (("| Repeat check, voted: equal of 60 | 53 of 60 |", "| Repeat check, voted: equal of 61 | 54 of 61 |"),),
            )
            self._mutate(
                mutated_repo,
                self._BM02_REL,
                (
                    ("| FactCG-DeBERTa-v3-Large | `0.8893` | `0.8704` to `0.9079` |", "| FactCG-DeBERTa-v3-Large | `0.8412` | `0.8101` to `0.8702` |"),
                    ("| FactCG-DeBERTa-v3-Large | `0.0050` | `-0.0211` to `0.0315` |", "| FactCG-DeBERTa-v3-Large | `0.0150` | `-0.0111` to `0.0415` |"),
                    ("NO_EVIDENCE together, `1,259` pairs", "NO_EVIDENCE together, `1,301` pairs"),
                    ("over the `508` SUPPORT pairs", "over the `511` SUPPORT pairs"),
                    ("did not see the end of `166` abstracts", "did not see the end of `171` abstracts"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._BM06_REL,
                (
                    ("`3,375` sentences in `521` abstracts", "`3,401` sentences in `523` abstracts"),
                    ("| `0.5622` | `0.5794` | `-0.0172` | `-0.0362` to `0.0026` |", "| `0.5712` | `0.5824` | `-0.0112` | `-0.0302` to `0.0086` |"),
                    ("| `0.5776` | `0.5794` | `-0.0018` |", "| `0.5866` | `0.5824` | `0.0042` |"),
                    ("| `0.4443` | `0.4744` | `-0.0301` | `-0.0390` to", "| `0.4523` | `0.4744` | `-0.0221` | `-0.0390` to"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._BM07_REL,
                (
                    ("`3,375` sentences in `521` abstracts", "`3,401` sentences in `523` abstracts"),
                    ("| P | `0.5923` | `0.6329` | `-0.0406` |", "| P | `0.5803` | `0.6329` | `-0.0526` |"),
                    ("| L | `0.6390` | `0.6329` | `0.0061` |", "| L | `0.6311` | `0.6329` | `-0.0018` |"),
                    ("| L | `0.5093` | `0.4744` | `0.0349` |", "| L | `0.5163` | `0.4744` | `0.0419` |"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._BM08_REL,
                (
                    ("`3,375` sentences in `521` abstracts", "`3,401` sentences in `523` abstracts"),
                    ("| W | `0.6166` | `0.6329` | `-0.0163` |", "| W | `0.6133` | `0.6329` | `-0.0196` |"),
                    ("| T | `0.4543` | `0.4744` | `-0.0201` |", "| T | `0.4522` | `0.4744` | `-0.0222` |"),
                    # One bar for all, as the record has it: the loss that is ruled out follows it.
                    ("a difference of at least `0.03` and an interval above `0`", "a difference of at least `0.04` and an interval above `0`"),
                    ("the interval lies wholly above `-0.03`", "the interval lies wholly above `-0.04`"),
                    ("a loss of `0.03` or more is ruled out by the interval", "a loss of `0.04` or more is ruled out by the interval"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._BM09_REL,
                (
                    ("`3,375` sentences in `521` abstracts", "`3,401` sentences in `523` abstracts"),
                    ("| `0.5397` | `0.5621` | `-0.0224` | `-0.0310` to `-0.0132` |", "| `0.5302` | `0.5621` | `-0.0319` | `-0.0402` to `-0.0231` |"),
                    ("L is above S by `0.0349` (BM-07)", "L is above S by `0.0419` (BM-07)"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._OOD07_REL,
                (
                    ("**`0.9375`** (`225` of `240`) | `0.9000` to `0.9708`", "**`0.9125`** (`219` of `240`) | `0.8750` to `0.9500`"),
                    ("**`-0.01875`** | `-0.0500` to `0.0125`", "**`-0.04375`** | `-0.0750` to `-0.0110`"),
                    ("is `0.9079` (`217` of `239`)", "is `0.8912` (`213` of `239`)"),
                    ("| `0.9079` (`217` of `239`) |", "| `0.8912` (`213` of `239`) |"),
                    ("| `-0.0481` | `-0.0816` to `-0.0126` |", "| `-0.0649` | `-0.0980` to `-0.0290` |"),
                ),
            )
            self._mutate(mutated_repo, "docs/todo-01-experiments.md", (("recall `0.9375` (`225` of `240`)", "recall `0.9125` (`219` of `240`)"),))
            self._mutate(
                mutated_repo,
                self._MV134_REL,
                (
                    ("agreed role before and after, 45 have", "agreed role before and after, 46 have"),
                    ("| private | 6037 | 3736 | 3691 | 45 |", "| private | 6037 | 3736 | 3690 | 46 |"),
                    ("the role target of 1,061 of", "the role target of 1,062 of"),
                    ("Gemma says yes on 36 % of the sentences, Qwen on 26 %. Of the 868", "Gemma says yes on 37 % of the sentences, Qwen on 25 %. Of the 869"),
                    ("| private | gemma | 5999 | 2166 | 0.3611 |", "| private | gemma | 5999 | 2226 | 0.3711 |"),
                    ("| private | qwen | 6032 | 1550 | 0.2570 |", "| private | qwen | 6032 | 1531 | 0.2538 |"),
                    ("| private | 1418 | 748 | 120 |", "| private | 1418 | 749 | 120 |"),
                    ("| private | `states_own_conclusion` | 6037 | 5131 | 0.8499 | 868 |", "| private | `states_own_conclusion` | 6037 | 5130 | 0.8498 | 869 |"),
                    ("All 868 enter", "All 869 enter"),
                ),
            )
            self._mutate(
                mutated_repo,
                "docs/todo-09-corpus.md",
                (("`45` of `3,736`", "`46` of `3,736`"), ("`1,061`", "`1,062`"), ("`36 %`", "`37 %`"), ("`26 %`", "`25 %`"), ("`868`", "`869`")),
            )
            self._mutate(
                mutated_repo,
                self._MV136_REL,
                (
                    ("| 0.4179 | 0.60 | 3358 sentences", "| 0.4312 | 0.60 | 3358 sentences"),
                    ("| 0.2500 (21 of 84) | 0.35 |", "| 0.2619 (22 of 84) | 0.35 |"),
                    ("| 0.0063 (21 of 3360) | 0.01 |", "| 0.0065 (22 of 3360) | 0.01 |"),
                    ("| 3062 | 0.4179 |", "| 3062 | 0.4312 |"),
                    ("| all | 3360 | 84 | 21 | 0.2500 | 0.0063 |", "| all | 3360 | 84 | 22 | 0.2619 | 0.0065 |"),
                    ("| all | gemma | 3358 | 288 | 0.0858 |", "| all | gemma | 3358 | 302 | 0.0899 |"),
                    ("| all | qwen | 3360 | 92 | 0.0274 |", "| all | qwen | 3360 | 105 | 0.0313 |"),
                ),
            )
            self._mutate(
                mutated_repo,
                "docs/todo-09-corpus.md",
                (("Kappa `0.4179`", "Kappa `0.4312`"), ("`21` of `84` agreed yes without the limitation role, `0.25`", "`22` of `84` agreed yes without the limitation role, `0.26`"))
                + (("`0.0063` of all", "`0.0065` of all"), ("`8.6 %`", "`9.0 %`"), ("`2.7 %`", "`3.1 %`")),
            )
            self._mutate(
                mutated_repo,
                self._MV130_REL,
                (
                    ("| 0.2261, **missed** | the same | 0.3763, **missed** |", "| 0.2460, **missed** | the same | 0.3844, **missed** |"),
                    ("| 358 | 301 | 24 | 23 | 10 | 0.2261 |", "| 357 | 299 | 24 | 23 | 11 | 0.2460 |"),
                    ("| 362 | 270 | 38 | 25 | 29 | 0.3763 |", "| 362 | 269 | 38 | 25 | 30 | 0.3844 |"),
                ),
            )
            self._mutate(
                mutated_repo,
                "docs/todo-09-corpus.md",
                (("kappa `0.2261` on the section and `0.3763`", "kappa `0.2460` on the section and `0.3844`"),)
                + (("macro-F1 `0.0101` (`-0.0161` to `0.0381`), P@5 `0.0024` (`-0.0028` to `0.0078`)", "macro-F1 `0.0141` (`-0.0121` to `0.0421`), P@5 `0.0054` (`0.0002` to `0.0108`)"),)
                + (("`4,165` private", "`4,201` private"),),
            )
            self._mutate(
                mutated_repo,
                self._MV137_REL,
                (
                    ("| D128 | `0.4830` | `0.4729` | `0.0101` | `-0.0161` to `0.0381` |", "| D128 | `0.4870` | `0.4729` | `0.0141` | `-0.0121` to `0.0421` |"),
                    ("| D128 | `0.3927` | `0.3903` | `0.0024` | `-0.0028` to `0.0078` |", "| D128 | `0.3957` | `0.3903` | `0.0054` | `0.0002` to `0.0108` |"),
                    ("the `4,165` private sentences", "the `4,201` private sentences"),
                ),
            )
            self._mutate(
                mutated_repo,
                self._OOD08_REL,
                (
                    ("is `0.9615`. The fast score alone reaches `0.9635`. The difference is `-0.0021`", "is `0.9604`. The fast score alone reaches `0.9635`. The difference is `-0.0031`"),
                    ("| `0.9635` | `0.9500` to `0.9760` | `0.9615` |", "| `0.9635` | `0.9500` to `0.9760` | `0.9604` |"),
                    ("**`-0.0021`**", "**`-0.0031`**"),
                    ("| `0.9646` (`463` of `480`) |", "| `0.9625` (`462` of `480`) |"),
                    ("only `11` of F's `28` errors (`8` paraphrases", "only `10` of F's `28` errors (`7` paraphrases"),
                ),
            )
            self._mutate(
                mutated_repo,
                "docs/todo-01-experiments.md",
                (("`0.9615` with the model in the band, difference `-0.0021`", "`0.9604` with the model in the band, difference `-0.0031`"), ("Only `11` of", "Only `10` of")),
            )
            with self._wide(54):
                _res_mut, mutated_html = self._build(mutated_repo, tmp_path / "mutated-out")
            self.assertEqual(
                html.unescape(self._paragraph(mutated_html, "Newest results")),
                head_wide
                + vf09
                + ir04
                + ly08
                + d210
                + d208
                + d203
                + d199
                + d198
                + d194
                + d193
                + d191
                + mv123
                + mv154
                + mv153
                + mv152
                + mv151
                + mv150
                + mv149
                + mv139
                + mv148
                + mv147
                + mv146
                + mv145
                + mv144
                + mv143
                + mv142
                + mv131
                + mv141
                + mv135
                + mv138
                + ood08.replace("0.9615", "0.9604").replace("-0.0021", "-0.0031").replace("Only 11", "Only 10")
                + mv137.replace("+0.010, interval -0.016 to +0.038", "+0.014, interval -0.012 to +0.042").replace("+0.002, -0.003 to +0.008", "+0.005, +0.000 to +0.011").replace("4,165", "4,201")
                + mv130.replace("0.23", "0.25").replace("0.38", "0.38")
                + mv136.replace("0.418", "0.431")
                + mv134.replace("(45 of", "(46 of").replace("1,061", "1,062").replace("36%", "37%").replace("26%", "25%").replace("868", "869")
                + ood07.replace("225 of 240 (recall 0.938", "219 of 240 (recall 0.913").replace("-0.019 against", "-0.044 against")
                .replace("-0.050 to +0.013", "-0.075 to -0.011").replace("0.908 (-0.048, interval -0.082 to -0.013", "0.891 (-0.065, interval -0.098 to -0.029")
                + bm09.replace("0.540 against 0.562; -0.022, interval -0.031 to -0.013; 3,375", "0.530 against 0.562; -0.032, interval -0.040 to -0.023; 3,401")
                + bm08.replace("-0.016 and", "-0.020 and").replace("and -0.020 against", "and -0.022 against").replace("0.03", "0.04")
                + bm07.replace("-0.041", "-0.053").replace("+0.006", "-0.002").replace("+0.035", "+0.042")
                + bm06.replace("-0.017 and -0.002 against its 0.579, 3,375", "-0.011 and +0.004 against its 0.582, 3,401").replace("and -0.030 against", "and -0.022 against")
                + bm02.replace("0.89 and", "0.84 and").replace("1,259", "1,301").replace("166", "171").replace("+0.005", "+0.015").replace("508", "511")
                + mv133.replace("57 of 60", "58 of 61").replace("≥ 53", "≥ 54").replace("24 of 40", "25 of 44").replace("Gemma on 10", "Gemma on 12")
                + mv132.replace("200 public", "210 public").replace("20 of 40", "21 of 44").replace("on 8 (12 and 5", "on 9 (13 and 6")
                + mv127.replace("0.628 against 0.627, 2,612", "0.613 against 0.611, 2,599").replace("(0.56,", "(0.53,").replace("bar 0.60)", "bar 0.62)")
                + mv128.replace("kappa 0.64", "kappa 0.62").replace("2,614", "2,601").replace("0.55 on", "0.53 on").replace("909", "911")
                + mv126.replace("+0.036 (+0.005 to +0.072)", "+0.041 (+0.010 to +0.083)").replace("2,171", "2,200").replace("-0.12)", "-0.15)")
                + " Private repetition cut-off on public text, not refit (OOD-06): on 40 public documents it catches 433/480"
                " paraphrases and spares 79/108 recap and 213/240 same-topic pairs (each bar ≥ 0.80); only paraphrases by"
                " the same two models, not repetitions people write; recap in prose unmeasured; negative, bar missed."
                " The fact checker FactCG, called as its authors do (MV-125): the negatives of MV-115 (support for a claim,"
                " 260 paragraphs) and MV-121 (misplaced sentences, 5,310 items) do not all hold; alone it is at chance"
                " on MV-115 (Recall@5 0.14 against 0.12, the auditor’s post hoc figure); a finding on these data, not FactCG in general (audit)."
                " Role labels on public text (OOD-05): 301 of 841 sentences from 37 public documents kept, where two reads"
                " by one model agree (stable, not shown correct); no usable mark labels; no model trained in this run;"
                " the set’s own conditions missed, not a gate result."
                " Repetition versus recap on public text (OOD-04): ROC-AUC 0.74 of the zero-shot NLI score, 811 pairs"
                " from 38 public documents; recap in prose unmeasured; negative, bar missed."
                " Trained checkpoint for the one-shot test-half evaluation (MV-122): 6,112 LLM-labelled sentences;"
                " evaluation not run, the operator’s to open; few of the 61 agreed certainty-mark positives read under"
                " the new definition (audit); bundle not ready, not a gate result."
                " Spotting model-default style on two unseen model families (MV-120): ROC-AUC 0.69 (bar ≥ 0.75),"
                " 471 rewritten sentences; on untouched text 4.25 false flags per document (bar ≤ 5.0), recall at"
                " that bar about 0.5 to 0.7, imprecise (audit); bar missed on signal, reached on flag volume."
                " Misplaced sentences, NLI features added (MV-121): precision 0.75 at recall 0.51, 0.92 false flags per"
                " document (bar ≤ 1.0), 5,301 items; bar reached."
                " Support for a claim, 40 candidates reranked by LLMs (MV-119): Recall@5 0.84 (bar ≥ 0.80),"
                " 275 paragraphs; bar reached.",
            )
            mutated_rows = self._table_rows(mutated_html)
            for item, changes in (
                ("MV-136", (("0.4179", "0.4312"),)),
                ("MV-130", (("0.2261", "0.2460"), ("0.3763", "0.3844"))),
                ("MV-137", (("+0.0101 [-0.0161, 0.0381]", "+0.0141 [-0.0121, 0.0421]"), ("+0.0024 [-0.0028, 0.0078]", "+0.0054 [0.0002, 0.0108]"))),
                ("OOD-08", (("0.9615", "0.9604"), ("-0.0021", "-0.0031"))),
            ):
                cells = wide_rows[item]
                for old, new in changes:
                    cells = cells.replace(old, new)
                self.assertNotEqual(cells, wide_rows[item])
                self.assertEqual(mutated_rows[item], cells)
            self.assertEqual(
                mutated_rows["MV-134"],
                wide_rows["MV-134"].replace("45/", "46/").replace("1,061", "1,062").replace("36%", "37%").replace("26%", "25%").replace("868", "869"),
            )
            self.assertEqual(
                mutated_rows["MV-117/118"],
                "RD-02/G-07.3 | partial_signal_below_bar 0.7811;"
                " fast_sec_clears_ablation_and_len_ctrl_bar 0.8411 B1 13.2050→7.1250FF",
            )
            self.assertEqual(mutated_rows["MV-119"], "G-07.2 | rescues_g07_2_bar 0.8350 [0.7811, 0.8802] vs 0.6555/0.6930")
            self.assertEqual(mutated_rows["MV-121"], "G-05 | clears_g05_placement_bar P@R50 0.7455 0.9150FF hit 0.4396")
            self.assertEqual(
                mutated_rows["MV-120"],
                "G-06 | partial_cross_family_transfer 0.6912 [0.6400, 0.7388]; actionable_corpus_ff_volume 4.2500FF",
            )
            self.assertEqual(mutated_rows["MV-122"], "D-119 | production_bundle_not_ready 6,112s")
            self.assertEqual(mutated_rows["OOD-04"], "D-118 | partial_ood_rd02_signal; 0.7450 [0.7012, 0.7901]")
            self.assertEqual(mutated_rows["OOD-05"], "D-119 | topup_gate_failed, no project gate; 301/841 roles, no marks")
            self.assertEqual(
                mutated_rows["MV-125"],
                "G-07.2/G-05 | factcg_negatives_change_in_published_format, not FactCG in general (audit);"
                " MV-115 Recall@5 0.1350 vs chance 0.1249 (auditor, post hoc)",
            )
            self.assertEqual(
                mutated_rows["OOD-06"],
                "D-118 | cutoff_transfers_in_part, same paraphrasers, prose recap unmeasured; 0.9021/0.7315/0.8875",
            )
            self.assertNotIn("strong_ood_rd02_generalization", mutated_html)
            self.assertNotIn("transfer-only", mutated_html)
            self.assertNotIn("ranking transfers", mutated_html)
            for stale in (
                "0.9924",
                "0.8146",
                "8.8333",
                "0.6773",
                "0.7834",
                "1.4167",
                "0.3768",
                "5,208",
                "0.8530",
                "150.31",
                "459 rewritten",
                "6,037 LLM-labelled",
                "of the 53 agreed",
                "0.9889",
                "828 pairs",
                "639",
                "837",
                "0.1210",
                "0.1133",
                "459/480",
                "0.9563",
            ):
                self.assertNotIn(stale, mutated_html, f"Figure {stale!r} of the unmutated record survived the mutation")
            # Everything outside the twenty-four sentences and their rows is untouched by the mutation.
            def rest(page: str) -> str:
                return re.sub(
                    r"<p><strong>Newest results</strong>.*?(?=<p><strong>Next)|<tr><td>(?:MV-1(?:17/118|19|21|20|22|25|26|27|28|30|32|33|34|36|37)|OOD-0[45678]|BM-0[26789])</td>.*?</tr>",
                    "",
                    page,
                    flags=re.DOTALL,
                )

            self.assertEqual(rest(mutated_html), rest(wide_html))
            # Both outcomes of each of the two bars of MV-120, at unit level.
            self.assertEqual(
                build_dev_log._TWO_BAR_OUTCOME,
                {
                    (True, True): "both bars reached",
                    (True, False): "bar reached on signal, missed on flag volume",
                    (False, True): "bar missed on signal, reached on flag volume",
                    (False, False): "negative, both bars missed",
                },
            )

            # 5) The shared basis is said once only while it is shared.
            self._mutate(mutated_repo, self._MV121_REL, (("`24` non-MV-33 discovery documents, `5` verbatim", "`22` non-MV-33 discovery documents, `5` verbatim"),))
            with self._wide(54):
                _res_docs, docs_html = self._build(mutated_repo, tmp_path / "docs-out")
            self.assertTrue(
                self._paragraph(docs_html, "Newest results").startswith(
                    " (provisional; G-03, G-04 passed; 0/6 live signal flags (I6)). Stage-1 proposals, live local-LLM bridge &amp; service hardening through VF-09 (VF-09)"
                )
            )
            # It is "each" while no shown result names documents of its own, and "unless said"
            # as soon as one does (the OOD rows: public documents, in their own sentences).
            todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
            decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
            private_only = [r for r in readings.values() if "docs_said" not in r]
            self.assertTrue(
                self._paragraph(build_dev_log.render_html(todo_data, decisions, private_only), "Newest results").startswith(
                    " (provisional, 24 documents each; no gate pass). The fact"
                )
            )
            self.assertEqual(readings["OOD-04"]["docs"], "40")
            self.assertEqual(
                [(r["item"], r["docs"]) for r in readings.values() if "docs_said" in r],
                [("OOD-04", "40"), ("OOD-05", "39"), ("OOD-06", "40")]
                + [("MV-126", "37"), ("MV-128", "43"), ("MV-127", ""), ("MV-132", "40"), ("MV-133", "40"), ("BM-02", ""), ("BM-06", ""), ("BM-07", ""), ("BM-08", ""), ("BM-09", ""), ("OOD-07", ""), ("MV-134", ""), ("MV-136", ""), ("MV-130", ""), ("MV-137", ""), ("OOD-08", ""), ("MV-138", ""), ("MV-135", ""), ("MV-141", ""), ("MV-131", ""), ("MV-142", ""), ("MV-143", ""), ("MV-144", ""), ("MV-145", ""), ("MV-146", ""), ("MV-147", ""), ("MV-148", ""), ("MV-139", ""), ("MV-149", ""), ("MV-150", ""), ("MV-151", ""), ("MV-152", ""), ("MV-153", ""), ("MV-154", ""), ("MV-123", ""), ("D-191", ""), ("D-193", ""), ("D-194", ""), ("D-198", ""), ("D-199", ""), ("D-203", ""), ("D-208", ""), ("D-210", ""), ("LY-08", ""), ("IR-04", ""), ("VF-09", "")],
            )

            # 6) Only the newest results get a sentence and a row of their own; an older one
            #    stays in the table, in the shared row.
            with mock.patch.object(build_dev_log, "_TLDR_NEWEST", 1), mock.patch.object(build_dev_log, "_OLDER_NAMED", 2):
                _res_one, one_html = self._build(DOCS, tmp_path / "one-out")
            # Its documents are not counted in the record, so the head names no count for it.
            one_newest = html.unescape(self._paragraph(one_html, "Newest results"))
            self.assertEqual(
                one_newest,
                " (provisional; no gate pass)." + vf09,
            )
            for older in ("IR-04", "LY-08", "D-210", "D-208", "D-203", "D-199", "D-198", "D-194", "D-193", "D-191", "MV-123", "MV-154", "MV-153", "MV-152", "MV-151", "MV-150", "MV-149", "MV-139", "MV-148", "MV-147", "MV-146", "MV-145", "MV-144", "MV-143", "MV-142", "MV-131", "MV-141", "MV-135", "MV-138", "OOD-08", "MV-137", "MV-130", "MV-136", "MV-134", "OOD-07", "BM-09", "BM-08", "BM-06", "BM-02", "MV-133", "MV-132", "MV-127", "MV-128", "MV-126", "OOD-06", "MV-125", "MV-117"):
                self.assertNotIn(f"({older}):", one_newest)
            one_rows = self._table_rows(one_html)
            self.assertEqual(list(one_rows)[-2:], ["LY-08/IR-04", "VF-09"])
            self.assertEqual(
                one_rows["LY-08/IR-04"],
                "D-210 / Stage-1/D-210 / Stage-1 | "
                + older_rows["LY-08"].split(" | ", 1)[1]
                + "; "
                + older_rows["IR-04"].split(" | ", 1)[1],
            )
            self.assertEqual(one_rows["VF-09"], rows["VF-09"])
            with mock.patch.object(build_dev_log, "_OLDER_NAMED", 2):
                two_older = build_dev_log.render_html(
                    build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md"),
                    build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100),
                    list(readings.values()),
                )
            self.assertEqual(
                self._table_rows(two_older)["LY-08/IR-04"],
                "D-210 / Stage-1/D-210 / Stage-1 | "
                + older_rows["LY-08"].split(" | ", 1)[1]
                + "; "
                + older_rows["IR-04"].split(" | ", 1)[1],
            )

            # 7) The headroom rule (row LP-18, round 258): the paragraph holds a budget of
            #    characters. When the newest results do not fit, the oldest of them moves to the
            #    table only, then the next oldest; the newest always keeps its sentence. Nothing
            #    is cut out of a sentence, and the caps are not raised.
            newest_all = [r for r in readings.values() if "tldr" in r]
            order = ["MV-117", "MV-118", "MV-119", "MV-121", "MV-120", "MV-122", "OOD-04", "OOD-05", "MV-125", "OOD-06"]
            order += ["MV-126", "MV-128", "MV-127", "MV-132", "MV-133", "BM-02", "BM-06", "BM-07", "BM-08", "BM-09", "OOD-07", "MV-134", "MV-136", "MV-130", "MV-137", "OOD-08", "MV-138", "MV-135", "MV-141", "MV-131", "MV-142", "MV-143", "MV-144", "MV-145", "MV-146", "MV-147", "MV-148", "MV-139", "MV-149", "MV-150", "MV-151", "MV-152", "MV-153", "MV-154", "MV-123", "D-191", "D-193", "D-194", "D-198", "D-199", "D-203", "D-208", "D-210", "LY-08", "IR-04", "VF-09"]  # in the order their last records merged
            self.assertEqual([r["item"] for r in newest_all], order)
            sentences = [build_dev_log._tldr_sentence(r) for r in newest_all]
            self.assertEqual([" " + sentence for sentence in sentences[-46:]], [mv126, mv128, mv127, mv132, mv133, bm02, bm06, bm07, bm08, bm09, ood07, mv134, mv136, mv130, mv137, ood08, mv138, mv135, mv141, mv131, mv142, mv143, mv144, mv145, mv146, mv147, mv148, mv139, mv149, mv150, mv151, mv152, mv153, mv154, mv123, d191, d193, d194, d198, d199, d203, d208, d210, ly08, ir04, vf09])

            def shown_with(budget: int) -> list[str]:
                with mock.patch.object(build_dev_log, "_TLDR_CHARS", budget):
                    return [r["item"] for r in build_dev_log.newest_shown(newest_all)]

            def chars(n: int) -> int:
                return sum(len(sentence) + 1 for sentence in sentences[-n:]) - 1

            self.assertEqual([r["item"] for r in build_dev_log.newest_shown(newest_all)], order[-1:])
            self.assertLessEqual(chars(1), build_dev_log._TLDR_CHARS)
            self.assertGreater(chars(2), build_dev_log._TLDR_CHARS)
            self.assertEqual(shown_with(chars(4)), order[-4:])
            self.assertEqual(shown_with(chars(4) - 1), order[-3:])
            self.assertEqual(shown_with(chars(3) - 1), order[-2:])
            self.assertEqual(shown_with(chars(2) - 1), order[-1:])
            self.assertEqual(shown_with(1), order[-1:])
            self.assertEqual(shown_with(10**6), order[-4:])  # never more than `_TLDR_NEWEST`
            self.assertEqual(build_dev_log.newest_shown([]), [])
            self.assertEqual(build_dev_log.PAGE_CAPS, {"bytes": 12400, "words": 1200, "prose": 500})

            # 8) The shared row of older results does not grow with each refresh (row LP-18, round
            #    259): it names at most `_OLDER_NAMED`, the newest of them. The oldest leaves the
            #    page first, and the pointer to the records still covers it.
            #    At its present limit of none the page has no such row: without its sentence a row like
            #    OOD-07's does not say what was measured.
            self.assertEqual(build_dev_log._OLDER_NAMED, 0)
            for limit, label in ((0, "OOD-01"), (1, "IR-04"), (2, "LY-08/IR-04"), (3, "D-210/LY-08/IR-04"), (20, "MV-147/148/139/149–154/123/D-191/193/194/198/199/203/208/210/LY-08/IR-04")):
                with mock.patch.object(build_dev_log, "_OLDER_NAMED", limit):
                    page = build_dev_log.render_html(todo_data, decisions, list(readings.values()))
                self.assertEqual(list(self._table_rows(page))[-2:], [label, *order[-1:]])
                self.assertIn("(BM-02/06/07/08/09 &amp; OOD-01/02/04/05/06/07/08 &amp; MV-42–MV-123/125/126/127/128/130/131/132/133/134/135/136/137/138/139/141/142/143/144/145/146/147/148/149/150/151/152/153/154 audited;", page)
            # One more result: the row names as many as before, one result further on.
            later = {**readings["MV-132"], "item": "MV-155"}
            page = build_dev_log.render_html(todo_data, decisions, [*readings.values(), later])
            self.assertEqual(list(self._table_rows(page))[-3:], ["OOD-01", "VF-09", "MV-155"])
            self.assertNotIn("MV-126", page)
            self.assertIn("(BM-02/06/07/08/09 &amp; OOD-01/02/04/05/06/07/08 &amp; MV-42–MV-123/125/126/127/128/130/131/132/133/134/135/136/137/138/139/141/142/143/144/145/146/147/148/149/150/151/152/153/154/155 audited;", page)

            # 9) The pointer's range of MV rows stops at the first watched row without an audited
            #    result (MV-123 is held, MV-124 in progress): it never claims such a row.
            for numbers, said in (
                ([42, 84, 118], "MV-42–MV-118"),
                ([42, 118, 119, 121], "MV-42–MV-119/121"),
                ([42, 118, 119, 121, 120, 122], "MV-42–MV-122"),
                ([42, 118, 119, 121, 120, 122, 125], "MV-42–MV-122/125"),
                ([42, 118, 120], "MV-42–MV-118/120"),
            ):
                self.assertEqual(build_dev_log._audited_mv(numbers), said)

    def test_missing_record_or_wanted_line_stops_the_build_and_names_it(self) -> None:
        from unittest import mock

        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)

            def failing_build(label: str, change) -> str:
                repo = _copy_fixture(tmp_path / f"repo-{label}")
                change(repo)
                out_dir = tmp_path / f"out-{label}"
                with self.assertRaises(SystemExit) as ctx:
                    self._build(repo, out_dir)
                self.assertFalse(out_dir.exists(), "A stopped build must write nothing")
                message = str(ctx.exception)
                self.assertTrue(message.startswith("dev-log: "), message)
                self.assertIn("wanted", message)
                self.assertIn("build stops", message)
                return message

            # 1) A results record the page claims to cover is absent: the message names the file and the row.
            catalog = {e["item"]: e["path"] for e in build_dev_log._READING_CATALOG}
            self.assertEqual(catalog["MV-119"], self._MV119_REL)
            self.assertEqual(catalog["MV-121"], self._MV121_REL)
            self.assertEqual(catalog["MV-120"], self._MV120_REL)
            self.assertEqual(catalog["MV-122"], self._MV122_REL)
            self.assertEqual(catalog["OOD-04"], self._OOD04_REL)
            self.assertEqual(catalog["OOD-05"], self._OOD05_REL)
            self.assertEqual(catalog["MV-125"], self._MV125_REL)
            self.assertEqual(catalog["OOD-06"], self._OOD06_REL)
            # Newest rows and older ones alike: every row of the catalog is claimed by the page.
            for item in ("MV-136", "MV-134", "OOD-07", "BM-09", "BM-08", "BM-07", "BM-06", "BM-02", "MV-133", "MV-132", "MV-127", "MV-128", "MV-126", "OOD-06", "MV-125", "OOD-05", "OOD-04", "MV-120", "MV-122", "MV-119", "MV-121", "MV-117", "MV-84", "OOD-01", "G-01"):
                rel = catalog[item]
                with self.subTest(missing_record=item):
                    message = failing_build(f"no-{item.lower()}", lambda repo, rel=rel: (repo / rel).unlink())
                    self.assertIn(rel, message)
                    self.assertIn(f"the results record of {item}", message)

            # The record of MV-127's first round is claimed too, and so are the two rulings and the row
            # its sentence follows.
            message = failing_build("no-round-1", lambda repo: (repo / self._MV127_FIRST_REL).unlink())
            self.assertIn(self._MV127_FIRST_REL, message)
            self.assertIn("the results record of MV-127, round 1", message)
            # So is the record of MV-133's admission: which Claude model was admitted stands there.
            message = failing_build("no-admission", lambda repo: (repo / self._MV133_ADMISSION_REL).unlink())
            self.assertIn(self._MV133_ADMISSION_REL, message)
            self.assertIn("the admission record of MV-133", message)
            for label, rel, pair, wanted in (
                ("no-ruling", "docs/decisions.md", ("are accepted into the scheme", "are discussed"), "accepted into the scheme"),
                ("no-reason", "docs/decisions.md", ("it removes two contradictions", "it is shorter"), "contradictions"),
                ("no-row", "docs/todo-09-corpus.md", ("- [x] **MV-127**", "- **MV-127**"), "the row of MV-127 with its checkbox"),
            ):
                with self.subTest(missing_source=label):
                    message = failing_build(label, lambda repo, rel=rel, pair=pair: self._mutate(repo, rel, (pair,)))
                    self.assertIn(wanted, message)
                    self.assertIn(rel.replace("-09-corpus", "*"), message)
            # The candidate mark of MV-128 follows the row of MV-127 (finding 1 of the review of PR #1686):
            # the operator decides on it before the scheme is frozen, so after that the page says only what
            # it was when it was read. Its table value says what the mark is (finding 3 of the review of
            # PR #1687). Before the freeze no decision freezes the scheme and the row is open.
            own = "mark for the author’s own conclusion:"
            still_open = ("a candidate for the operator, not in the scheme", f"{own} candidate, not in the scheme;")
            closed = ("a candidate when it was read", f"{own} candidate when read;")
            for mark, (candidate, verdict) in ((" ", still_open), ("~", still_open), ("x", closed)):
                with self.subTest(scheme_row=mark):
                    repo = _copy_fixture(tmp_path / f"scheme-{ord(mark)}")
                    if mark != "x":
                        self._mutate(repo, "docs/todo-09-corpus.md", (("- [x] **MV-127**", f"- [{mark}] **MV-127**"),))
                        self._mutate(repo, "docs/decisions.md", ((_FIXTURE_FREEZE, ""),))
                    with self._wide(45):  # MV-128 has a sentence and a row of its own there
                        _res, page = self._build(repo, tmp_path / f"scheme-out-{ord(mark)}")
                    newest = self._paragraph(page, "Newest results")
                    self.assertEqual(page.count("not frozen yet"), int(mark != "x"))
                    self.assertEqual(NOT_FROZEN in self._paragraph(page, "Next"), mark != "x")
                    self.assertEqual("<strong>Label scheme:</strong>" in page, mark == "x")
                    self.assertIn(f"; {candidate}.", newest)
                    self.assertTrue(self._table_rows(page)["MV-128"].startswith(f"D-135 | {verdict} "))
                    self.assertEqual("not in the scheme" in page, mark != "x")
                    (parsed,) = (r for r in build_dev_log.parse_audited_readings(repo) if r["item"] == "MV-128")
                    self.assertIn(f": {candidate} (kappa ", parsed["reading"])

            # 2) A verdict line is absent: the message names the file and the line it wanted.
            for rel, axis in (
                (self._MV117_REL, "rd02_fast_vs_slow_verdict"),
                (self._MV118_REL, "g07_3_sec_ablation_verdict"),
                (self._MV119_REL, "g07_2_ctx40_b2_slice_verdict"),
                (self._MV121_REL, "mv121_target_para_hit_verdict"),
                (self._MV120_REL, "g06_unperturbed_ff_volume_verdict"),
                (self._MV120_REL, "g06_topic_confound_cross_family_verdict"),
                (self._MV122_REL, "production_bundle_verdict"),
                (self._MV122_REL, "serve_verdict"),
                (self._OOD04_REL, "ood_rd02_generalization_verdict"),
                (self._OOD04_REL, "ood_fast_vs_slow_verdict"),
                (self._OOD04_REL, "ood_stem_vs_prose_gap_verdict"),
                (self._OOD04_REL, "ood_rd01_volume_verdict"),
                (self._OOD05_REL, "topup_gate_verdict"),
                (self._OOD05_REL, "mark_topup_verdict"),
                (self._MV125_REL, "mv125_factcg_negatives_summary_verdict"),
                (self._MV125_REL, "mv125_control_verdict"),
                (self._OOD06_REL, "ood06_cutoff_transfer_verdict"),
                (self._MV126_REL, "topup_effect_verdict"),
                (self._MV126_REL, "topup_marks_verdict"),
            ):
                with self.subTest(missing_verdict=axis):

                    def drop_line(repo: pathlib.Path, rel: str = rel, axis: str = axis) -> None:
                        path = repo / rel
                        lines = path.read_text(encoding="utf-8").splitlines()
                        kept = [ln for ln in lines if not ln.startswith((f"| `{axis}` ", f"{axis} = "))]
                        assert len(kept) == len(lines) - 1, f"Expected one verdict line of {axis} in {rel}"
                        path.write_text("\n".join(kept) + "\n", encoding="utf-8")

                    message = failing_build(f"no-{axis}", drop_line)
                    self.assertIn(rel, message)
                    self.assertIn(f"| `{axis}` | **`<verdict>`** |", message)

            # 3) A verdict outside the pre-registered vocabulary of a bar axis: no outcome is guessed.
            message = failing_build(
                "odd-verdict",
                lambda repo: self._mutate(
                    repo, self._MV119_REL, (("**`no_gain_over_mv110_and_mv112`**", "**`some_new_outcome`**"),)
                ),
            )
            self.assertIn(self._MV119_REL, message)
            self.assertIn("`g07_2_ctx40_rescue_bar_verdict`", message)
            self.assertIn("rescues_g07_2_bar beats_mv110_and_mv112_below_bar no_gain_over_mv110_and_mv112", message)
            self.assertIn("'some_new_outcome'", message)
            # The second bar axis of MV-120 has its own vocabulary, and the checkpoint has one too.
            # The volume axis's third pre-registered verdict (a pass at a stricter threshold only)
            # is one the page has no words for: such a record stops the build as well.
            message = failing_build(
                "odd-volume-verdict",
                lambda repo: self._mutate(
                    repo, self._MV120_REL, (("**`corpus_ff_volume_too_high`**", "**`high_conf_actionable_ff_volume`**"),)
                ),
            )
            self.assertIn(self._MV120_REL, message)
            self.assertIn("`g06_unperturbed_ff_volume_verdict`", message)
            self.assertIn("with one of actionable_corpus_ff_volume corpus_ff_volume_too_high;", message)
            self.assertIn("'high_conf_actionable_ff_volume'", message)
            message = failing_build(
                "odd-bundle-verdict",
                lambda repo: self._mutate(
                    repo, self._MV122_REL, (("| `production_bundle_verdict` | `production_bundle_ready` |", "| `production_bundle_verdict` | `bundle_maybe` |"),)
                ),
            )
            self.assertIn(self._MV122_REL, message)
            self.assertIn("production_bundle_ready production_bundle_not_ready", message)
            message = failing_build(
                "odd-ood-verdict",
                lambda repo: self._mutate(
                    repo, self._OOD04_REL, (("**`strong_ood_rd02_generalization`**", "**`ood_rd02_mostly_generalizes`**"),)
                ),
            )
            self.assertIn(self._OOD04_REL, message)
            self.assertIn("`ood_rd02_generalization_verdict`", message)
            self.assertIn("strong_ood_rd02_generalization partial_ood_rd02_signal ood_rd02_fails_to_generalize", message)
            self.assertIn("'ood_rd02_mostly_generalizes'", message)

            # The three newest have their vocabularies too. The third pre-registered verdict of MV-125
            # (the control stopped the run) is one the page has no words for.
            for label, rel, pair, wanted in (
                ("odd-topup", self._OOD05_REL, ("\ntopup_gate_verdict = topup_gate_passed\n", "\ntopup_gate_verdict = topup_gate_maybe\n"), "topup_gate_passed topup_gate_failed; found 'topup_gate_maybe'"),
                ("odd-factcg", self._MV125_REL, ("**`factcg_negatives_hold_in_published_format`**", "**`control_stopped_run`**"), "found 'control_stopped_run'"),
                ("odd-cutoff", self._OOD06_REL, ("all `40` documents) | **`cutoff_transfers`** |", "all `40` documents) | **`cutoff_works`** |"), "cutoff_transfers cutoff_transfers_in_part cutoff_does_not_transfer; found 'cutoff_works'"),
                # The page has words for one end of MV-126 only: another pre-registered one stops it.
                ("other-topup", self._MV126_REL, ("| `topup_effect_verdict` | `topup_helps_public_without_private_harm` |", "| `topup_effect_verdict` | `no_clear_difference` |"), "with one of topup_helps_public_without_private_harm; found 'no_clear_difference'"),
            ):
                with self.subTest(odd=label):
                    message = failing_build(label, lambda repo, rel=rel, pair=pair: self._mutate(repo, rel, (pair,)))
                    self.assertIn(rel, message)
                    self.assertIn(wanted, message)

            # Finding 1 of the review of PR #1656: the labels that decide no outcome are checked
            # against their sets as well, for every axis a strict reader takes. Which axes those
            # are is watched, not listed: a reader that takes a new one needs a set for it.
            taken: dict[str, dict[str, str]] = {}
            entries = [e for e in build_dev_log._READING_CATALOG if "bar_reached" in e or e["item"] == "MV-135"]
            take = build_dev_log._Record.verdict
            for entry in entries:
                def noted(record, axis, entry=entry):
                    taken.setdefault(axis, entry)
                    return take(record, axis)

                with mock.patch.object(build_dev_log._Record, "verdict", noted):
                    build_dev_log._parse_single_reading(DOCS, entry)
            self.assertEqual(sorted(taken), sorted(build_dev_log._VERDICT_SETS))
            self.assertEqual(len({e["item"] for e in taken.values()}), len(entries) - 1)  # OOD-06 has its bar axis only
            odd_repo = _copy_fixture(tmp_path / "odd-labels")
            for axis, entry in taken.items():
                with self.subTest(odd_label=axis):
                    path = odd_repo / entry["path"]
                    text = path.read_text(encoding="utf-8")
                    odd, n = re.subn(
                        rf"(?m)^(\| `{axis}`[^|]*\| (?:\*\*)?`|{axis} = )[a-z0-9_]+", r"\g<1>weird_label", text, count=1
                    )
                    self.assertEqual(n, 1, f"no verdict line of {axis} in {entry['path']}")
                    path.write_text(odd, encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        build_dev_log._parse_single_reading(odd_repo, entry)
                    path.write_text(text, encoding="utf-8")
                    for said in (entry["path"], f"`{axis}`", build_dev_log._VERDICT_SETS[axis], "found 'weird_label'", "build stops"):
                        self.assertIn(said, str(ctx.exception))
            # And in a whole build, for the label the review changed.
            message = failing_build(
                "odd-label-in-a-build",
                lambda repo: self._mutate(
                    repo, self._OOD04_REL, (("**`fast_matches_or_beats_slow_ood`**", "**`weird_label`**"),)
                ),
            )
            self.assertIn("`ood_fast_vs_slow_verdict`", message)

            # 4) A figure line is absent (the verdict is there): the message names the file and the pattern.
            message = failing_build(
                "no-figure",
                lambda repo: self._mutate(repo, self._MV121_REL, (("`deberta_nli.median_ms = 190.29`", "(median withheld)"),)),
            )
            self.assertIn(self._MV121_REL, message)
            self.assertIn("wanted a line matching", message)
            self.assertIn("median_ms", message)
            for label, rel, pair, wanted in (
                ("no-positives", self._MV122_REL, ("There are only 53 agreed positives.", "There are few agreed positives."), "agreed positives"),
                ("no-sentences", self._MV122_REL, ("6,037 labelled sentences.", "many labelled sentences."), "labelled sentences"),
                ("no-claim", self._MV122_REL, ("**No figure here estimates how well this checkpoint generalises**", "Some figures follow"), "No figure here estimates"),
                ("no-sources", self._MV120_REL, ("`459` `n_both_valid` source sentences", "the `n_both_valid` source sentences"), "n_both_valid"),
                ("no-recall", self._MV120_REL, ("`recall_at_5ff_per_doc = 0.2128`", "`recall_at_5ff_per_doc` withheld"), "recall_at_5ff_per_doc"),
                ("no-rule", self._MV120_REL, ("needs `ff_per_doc_at_p050 <= 5.0` or", "needs a low volume or"), "ff_per_doc_at_p050"),
                # OOD-04: the figure with its population, the tag of the lead arm, and the three
                # statements of the record that the reading of its audit rests on. Without one of
                # them the page would say more than the record does, so the build stops.
                ("no-ood-figure", self._OOD04_REL, ("`repetition_roc_auc = 0.988931` (95 % interval", "a high ROC-AUC (95 % interval"), "repetition_roc_auc"),
                ("no-ood-population", self._OOD04_REL, ("on `828` pooled pairs from `40` public documents", "on the pooled pairs"), "public documents"),
                ("no-ood-rows", self._OOD04_REL, ("has `828` rows: `480` planted", "has many rows: some planted"), "planted"),
                ("no-ood-tag", self._OOD04_REL, ("**public labels** | zero-shot score; cut-off refit |\n| `bge_cosine`", "**public labels** | zero-shot score |\n| `bge_cosine`"), "cut-off refit"),
                ("no-ood-ranking", self._OOD04_REL, ("so the ranking did not weaken on public text", "and the ranking is not compared"), "ranking did not weaken"),
                ("no-ood-refit", self._OOD04_REL, ("no arm clears it with zero fitting on public labels", "one arm clears it without any fitting"), "no arm clears it"),
                ("no-ood-prose", self._OOD04_REL, ("anything about telling a recap from a repetition in prose", "anything about older texts"), "telling a recap from a repetition in prose"),
                ("no-ood-prose-count", self._OOD04_REL, ("in `2` of `10` Gutenberg documents (`12` pairs)", "in few Gutenberg documents"), "Gutenberg documents"),
                ("no-ood-spend", self._OOD04_REL, ("cost **`$0.00` USD**", "cost little"), "USD"),
                # The three newest: the figures with their population, and the statements of the
                # record that the reading of each audit rests on.
                ("no-topup-kept", self._OOD05_REL, ("`639` of `837` candidates were kept", "most candidates were kept"), "candidates were kept"),
                ("no-topup-docs", self._OOD05_REL, ("`263` whole sections from `39` documents", "whole sections"), "whole sections"),
                ("no-topup-marks", self._OOD05_REL, ("holds **no mark label at all**", "holds some mark labels"), "no mark label at all"),
                ("no-topup-reads", self._OOD05_REL, ("Both reads come from one model", "The reads come from two models"), "Both reads come from one model"),
                ("no-topup-stable", self._OOD05_REL, ("**not that the label is correct**", "and that the label is correct"), "not that the label is correct"),
                ("no-topup-trained", self._OOD05_REL, ("Nothing was trained", "A model was trained"), "Nothing was trained"),
                ("no-factcg-figure", self._MV125_REL, ("FactCG alone rises from 0.0687 to 0.1210 `Recall@5`", "FactCG alone rises"), "FactCG alone rises"),
                ("no-factcg-chance", self._MV125_REL, ("the same pools give `Recall@5` `0.1133`", "the same pools do as well"), "random picks"),
                ("no-factcg-level", self._MV125_REL, ("a rise from below chance to chance", "a rise"), "below chance to chance"),
                ("no-factcg-items", self._MV125_REL, ("**MV-121:** `5,208` placement items", "**MV-121:** placement items"), "placement items"),
                ("no-cutoff-recall", self._OOD06_REL, ("**`0.9563`** (`459` of `480`)", "high"), "Recall on paraphrases"),
                ("no-cutoff-recap", self._OOD06_REL, ("**`0.9259`** (`100` of `108`)", "high"), "Recap specificity"),
                ("no-cutoff-topical", self._OOD06_REL, ("| Topical-overlap specificity | **`0.9708`** (`233` of `240`)", "| Topical-overlap specificity | high"), "Topical-overlap"),
                ("no-cutoff-prose", self._OOD06_REL, ("**Recap in prose is unmeasured**", "Recap in prose is fine"), "Recap in prose is unmeasured"),
                ("no-cutoff-models", self._OOD06_REL, ("come from the same two local models", "come from other models"), "same two local models"),
                # MV-126, MV-128, MV-127 and MV-132: the end each sentence is written for, the figures, and
                # the statements that say how each may be read.
                ("no-gain", self._MV126_REL, ("| +0.0357 | [+0.0049, +0.0720] |", "| a gain | |"), "public_clean"),
                ("no-all-text", self._MV126_REL, ("| `public_all_context_exposed` | 2,171 |", "| `all` | 2,171 |"), "public_all_context_exposed"),
                ("no-fragile", self._MV126_REL, ("(b) is +0.0318 [-0.0012, +0.0690]", "(b) is +0.0318 [+0.0012, +0.0690]"), "Without that one model"),
                ("no-harmed-mark", self._MV126_REL, ("one of the 14 differences read by this verdict", "none of the differences"), "one of the 14 differences"),
                ("no-mark-figure", self._MV126_REL, ("| -0.1220 | [-0.1871, -0.0666] |", "| lower | |"), "Marks, public_clean"),
                ("no-present-labels", self._MV126_REL, ("This result holds for the present labels only", "This result holds"), "present labels only"),
                ("other-end", self._MV128_REL, ("stored result:** `shown_to_the_operator_as_a_candidate`", "stored result:** `scheme_frozen_without_it`"), "shown_to_the_operator_as_a_candidate"),
                ("no-papers", self._MV128_REL, ("On the arXiv papers alone kappa is 0.552, below the bar", "On the arXiv papers it is lower"), "arXiv papers alone"),
                ("no-skew", self._MV128_REL, ("Qwen on 582.", "Qwen on fewer."), "Gemma does on"),
                ("no-scheme", self._MV128_REL, ("nothing is added to the scheme", "the mark is added to the scheme"), "nothing is added to the scheme"),
                ("other-wording", self._MV127_REL, ('"frozen": "M"', '"frozen": "C2"'), '"frozen": "(M)"'),
                ("no-reason-for-m", self._MV127_REL, ("not because it was shown to be better than P", "and it is better than P"), "shown to be better than P"),
                ("no-longer-weak", self._MV127_REL, ("0.586 (0.521 to 0.652) weak", "0.611 (0.551 to 0.652) pass"), "compare_or_contrast"),
                ("no-role-bar", self._MV127_REL, ("`pass`: at least 0.60 with its lower end", "`pass`: high enough, with its lower end"), "with its lower end"),
                ("shown-better", self._MV127_REL, ("+0.002 (-0.016 to +0.021) | -0.007", "+0.032 (+0.016 to +0.051) | -0.007"), "all "),
                ("other-best", self._MV127_FIRST_REL, ('"best": "M"', '"best": "P"'), '"best": "(M)"'),
                ("no-panel", self._MV132_REL, ("**Result: a panel of two, MiniMax-M3 and Kimi.**", "**Result: one judge.**"), "a panel of two"),
                ("judges-decide", self._MV132_REL, ("It decides nothing about the wording: M stays", "It decides the wording"), "decides nothing"),
                ("judges-right", self._MV132_REL, ("Siding with Qwen does not show that Qwen is right", "Qwen is right"), "Qwen is right"),
                ("no-sides", self._MV132_REL, ("20 of 40 sentences, against 8 for Gemma", "most sentences"), "side with Qwen"),
                ("no-other-question", self._MV132_REL, ("it was 12 and 5 of the same 40", "it was fewer"), "two sentences of the question"),
                ("judges-differ", self._MV132_REL, ("**No difference between the wordings is shown.**", "**C is better.**"), "No difference between the wordings"),
                # MV-133: every sentence of the record that says how Sonnet's answers may be read.
                ("other-claude-end", self._MV133_REL, ('**Result: "Sonnet is reported beside the others".**', '**Result: "Sonnet joins the panel".**'), "Sonnet is reported beside the others"),
                ("not-steady", self._MV133_REL, ("In the repeat check 57 of 60 votes were equal", "The repeat check was good"), "In the repeat check"),
                ("steady-is-right", self._MV133_REL, ("**Steadiness is not correctness.**", "**Steadiness shows correctness.**"), "Steadiness is not correctness"),
                ("claude-no-sides", self._MV133_REL, ("24 of 40 sentences, against 10 for Gemma", "most sentences"), "sides with Qwen"),
                ("claude-right", self._MV133_REL, ("This does not show that Qwen is right", "So Qwen is right"), "Qwen is right"),
                ("claude-differs", self._MV133_REL, ("**No difference between the wordings is shown.**", "**C is better.**"), "No difference between the wordings"),
                ("claude-gap", self._MV133_REL, ("+0.017 (-0.034 to +0.068)", "+0.047 (+0.014 to +0.068)"), "Mean of these two"),
                ("claude-independent", self._MV133_REL, ("Sonnet is not independent on this question", "Sonnet is independent on this question"), "not independent on this question"),
                ("claude-decides", self._MV133_REL, ("It decides nothing about the wording: M stays", "It decides the wording"), "decides nothing"),
                ("claude-windows", self._MV133_REL, ("has not been measured: every read here", "is good: every read here"), "window of two to four sentences"),
                ("claude-one-sentence", self._MV133_REL, ("No judge is supported for a verdict on a single sentence", "Sonnet may judge a single sentence"), "single sentence"),
                ("haiku-admitted", self._MV133_ADMISSION_REL, ("| End | all three | **admitted** | **not admitted** |", "| End | all three | **admitted** | **admitted** |"), "not admitted"),
                ("no-repeat-bar", self._MV133_ADMISSION_REL, ("| Repeat check, voted: equal of 60 | 53 of 60 |", "| Repeat check, voted | high |"), "Repeat check, voted"),
                # BM-02: the figures, whose labels they are, and every sentence that says how it may be read.
                ("checkers-claims", self._BM02_REL, ("`0.8704` to `0.9079` | **separates supported claims** |", "`0.8704` to `0.9079` | **not decided** |"), "FactCG-DeBERTa-v3-Large"),
                ("checkers-evidence", self._BM02_REL, ("`-0.0354` to `0.0212` | **no better than similarity** |", "`-0.0354` to `0.0212` | **not decided** |"), "DeBERTa-v3-large NLI"),
                ("checkers-no-bar", self._BM02_REL, ("needs an AUC of at least `0.80`", "needs a high AUC"), "needs an AUC of at least"),
                ("checkers-no-evidence-bar", self._BM02_REL, ("needs a difference of at least `0.05`", "needs a difference"), "needs a difference of at least"),
                ("checkers-no-pairs", self._BM02_REL, ("NO_EVIDENCE together, `1,259` pairs", "NO_EVIDENCE together"), "ROC-AUC of SUPPORT"),
                ("checkers-no-support", self._BM02_REL, ("over the `508` SUPPORT pairs", "over the SUPPORT pairs"), "SUPPORT pairs"),
                ("checkers-no-cut", self._BM02_REL, ("the NLI model did not see the end of `166` abstracts", "the NLI model saw every abstract"), "did not see the end"),
                ("checkers-whose-labels", self._BM02_REL, ("no expert of this project judged anything", "our expert agreed"), "no expert of this project"),
                ("checkers-our-pairs", self._BM02_REL, ("The figures say nothing about our own pairs", "The figures hold for our own pairs"), "our own pairs"),
                ("checkers-offered", self._BM02_REL, ("neither is offered again as evidence about support", "both are offered again as evidence about support"), "neither is offered again"),
                ("checkers-flag", self._BM02_REL, ("No flag, gate or threshold changes", "One flag changes"), "No flag, gate or threshold changes"),
                # BM-06 and BM-07 in the same way. Both tasks of a record have a table of the same form, so a
                # line that is gone from one task is not found in the other.
                ("encoders-roles", self._BM06_REL, ("`-0.0362` to `0.0026` | **no better than BGE-M3** |", "`-0.0362` to `0.0026` | **not decided** |"), "Qwen3-Embedding-0.6B"),
                ("encoders-examples", self._BM06_REL, ("`-0.0390` to `-0.0213` | **no better than BGE-M3** |", "`-0.0390` to `-0.0213` | **better than BGE-M3** |"), "modernbert-embed-base"),
                ("encoders-task", self._BM06_REL, ("## Task 2: examples with the same role", "## Examples"), "Task 2: examples with the same role"),
                ("encoders-no-bar", self._BM06_REL, ('"better than BGE-M3" needs at least `0.03`', '"better than BGE-M3" needs a gain'), "better than BGE-M3"),
                ("encoders-no-count", self._BM06_REL, ("dev and test together, `3,375` sentences", "dev and test together, all sentences"), "dev`? and `?test"),
                ("encoders-whose-labels", self._BM06_REL, ("no expert of this project judged anything", "our expert agreed"), "no expert of this project"),
                ("encoders-our-reports", self._BM06_REL, ("nothing about our own reports", "and so for our own reports"), "nothing about our own reports"),
                ("encoders-not-worse", self._BM06_REL, ("so task 1 does not show that either candidate is worse", "so both are worse"), "does not show that either candidate is worse"),
                ("encoders-list", self._BM06_REL, ("it leaves G-03.1's list unless a decision gives a new reason", "it stays on the list"), "unless a decision gives a new reason"),
                # The page says "Audited through": the record has to say that its audit confirmed the readings
                # (finding 1 of the review of PR #1698).
                ("encoders-audit", self._BM06_REL, ("the independent D-023 audit confirms all four readings", "the independent D-023 audit does not confirm the four readings"), "audit confirms all four readings"),
                ("context-audit", self._BM07_REL, ("The independent D-023 audit confirms all four readings", "The independent D-023 audit does not confirm the four readings"), "audit confirms all four readings"),
                ("encoders-flag", self._BM06_REL, ("No default, flag or gate changes", "One default changes"), "No default, flag or gate changes"),
                ("context-prefix-roles", self._BM07_REL, ("`-0.0581` to `-0.0234` | **no better than the sentence alone** |", "`-0.0581` to `-0.0234` | **not decided** |"), "no better than the sentence alone"),
                ("context-late-examples", self._BM07_REL, ("`0.0231` to `0.0478` | **better than the sentence alone** |", "`0.0231` to `0.0478` | **not decided** |"), "better than the sentence alone"),
                ("context-no-bar", self._BM07_REL, ('"better than the sentence alone" needs a difference of at least `0.03`', '"better than the sentence alone" needs a gain'), "better than the sentence alone"),
                ("context-no-count", self._BM07_REL, ("`test` together, `3,375` sentences", "`test` together, all sentences"), "dev`? and `?test"),
                ("context-whose-labels", self._BM07_REL, ("no expert of this project judged anything", "our expert agreed"), "no expert of this project"),
                ("context-our-reports", self._BM07_REL, ("nothing about our own reports", "and so for our own reports"), "nothing about our own reports"),
                ("context-falls", self._BM07_REL, ("with this prefix the figure falls", "with this prefix nothing changes"), "with this prefix the figure falls"),
                ("context-position", self._BM07_REL, ("This task has no correction for position, so L's gain may be position", "L's gain is the effect of context"), "gain may be position"),
                ("context-prefix-list", self._BM07_REL, ("it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason", "it stays"), "unless a decision gives a new reason"),
                ("context-late-list", self._BM07_REL, ("it stays on the list of G-03.2 undecided", "it is taken up"), "undecided"),
                ("context-flag", self._BM07_REL, ("No flag, gate or default changes", "One default changes"), "No flag, gate or default changes"),
                # BM-08: both tasks, the bars in their table, and every sentence that says how it may be read.
                ("transforms-roles", self._BM08_REL, ("`-0.0276` to `-0.0057` | **no better than the plain vector** |", "`-0.0276` to `-0.0057` | **not decided** |"), "no better than the plain vector"),
                ("transforms-examples", self._BM08_REL, ("`-0.0262` to `-0.0137` | **no better than the plain vector** |", "`-0.0262` to `-0.0137` | **better than the plain vector** |"), "no better than the plain vector"),
                ("shorter-roles", self._BM08_REL, ("`0.0038` to `0.0271` | **keeps the role** |", "`0.0038` to `0.0271` | **better than the plain vector** |"), "keeps the role"),
                ("shorter-examples", self._BM08_REL, ("`-0.0048` to `0.0074` | **keeps the role** |", "`-0.0048` to `0.0074` | **loses the role** |"), "keeps the role"),
                ("transforms-task", self._BM08_REL, ("## Task 1: the role of a sentence", "## Roles"), "Task 1: the role of a sentence"),
                ("transforms-no-bar", self._BM08_REL, ("a difference of at least `0.03` and an interval above `0`", "a gain"), "a difference of at least"),
                ("transforms-no-under", self._BM08_REL, ("a difference under `0.01`", "a small difference"), "a difference under"),
                ("shorter-no-bar", self._BM08_REL, ("the interval lies wholly above `-0.03`", "the interval is high enough"), "the interval lies wholly above"),
                ("shorter-nothing-lost", self._BM08_REL, ("It does not mean that nothing is lost", "So nothing is lost"), "It does not mean that nothing is lost"),
                ("shorter-gain", self._BM08_REL, ("The row has no reading for a gain of a D, so this decides nothing", "So D256 is better"), "no reading for a gain of a D"),
                ("shorter-sizes", self._BM08_REL, ("the first `512`, `256`, `128` principal components of C", "the first components of C"), "principal components of C"),
                ("shorter-candidate", self._BM08_REL, ("it is named with G-03.5 as a candidate for a smaller index", "it is the new index"), "as a candidate for a smaller index"),
                ("transforms-top", self._BM08_REL, ("removing the top two directions (T)", "removing the top three directions (T)"), "removing the top"),
                ("transforms-list", self._BM08_REL, ("it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason", "it stays"), "unless a decision gives a new reason"),
                ("transforms-list-too", self._BM08_REL, ("- **T, no better on both:** the same.", "- **T, no better on both:** it stays."), "T, no better on both"),
                ("transforms-no-count", self._BM08_REL, ("`test` together, `3,375` sentences", "`test` together, all sentences"), "dev`? and `?test"),
                ("transforms-whose-labels", self._BM08_REL, ("no expert of this project judged anything", "our expert agreed"), "no expert of this project"),
                ("transforms-our-reports", self._BM08_REL, ("nothing about our own reports", "and so for our own reports"), "nothing about our own reports"),
                ("transforms-audit", self._BM08_REL, ("The independent D-023 audit confirms all ten readings", "The independent D-023 audit confirms nine of the ten readings"), "audit confirms all ten readings"),
                ("transforms-flag", self._BM08_REL, ("No flag, gate or default changes", "One default changes"), "No flag, gate or default changes"),
                ("no-cutoff-people", self._OOD06_REL, ("anything about repetitions a writer makes unintentionally", "little else"), "repetitions a writer makes"),
                # BM-09: the one reading, its arms in their order, its bars, and every sentence that says how it may be read.
                ("place-reading", self._BM09_REL, ("`-0.0310` to `-0.0132` | **no better at the same place** |", "`-0.0310` to `-0.0132` | **not decided** |"), "no better at the same place"),
                ("place-heading", self._BM09_REL, ("## The reading", "## Readings"), "The reading"),
                ("place-arms", self._BM09_REL, ("| L' | S' | L' minus S' | Interval | Reading |", "| S' | L' | S' minus L' | Interval | Reading |"), "L' minus S'"),
                ("place-what-l-is", self._BM09_REL, ("late chunking: the whole abstract encoded once", "another arm"), "late chunking: the whole abstract encoded once"),
                ("place-what-s-is", self._BM09_REL, ("| S | the sentence alone,", "| S | the paragraph,"), "the sentence alone"),
                ("place-no-bar", self._BM09_REL, ("a difference of at least `0.03` and an interval above `0`", "a gain"), "a difference of at least"),
                ("place-no-under", self._BM09_REL, ("a difference under `0.01`", "a small difference"), "a difference under"),
                ("place-fifth", self._BM09_REL, ("take them only from the same fifth of their abstract", "take them from anywhere"), "only from the same (fifth)"),
                ("place-before", self._BM09_REL, ("With the whole pool L is above S by `0.0349` (BM-07)", "With the whole pool L is not above S"), "With the whole pool L is above S by"),
                ("place-no-count", self._BM09_REL, ("`test` together, `3,375` sentences", "`test` together, all sentences"), "dev`? and `?test"),
                ("place-whose-labels", self._BM09_REL, ("no expert of this project judged anything", "our expert agreed"), "no expert of this project"),
                ("place-our-reports", self._BM09_REL, ("nothing about our own reports", "and so for our own reports"), "nothing about our own reports"),
                ("place-audit", self._BM09_REL, ("The independent D-023 audit confirms the reading", "The independent D-023 audit is still to come"), "audit confirms the reading"),
                ("place-list", self._BM09_REL, ("it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason", "it stays"), "unless a decision gives a new reason"),
                # OOD-07: the reading, its rule, Granite beside it, every sentence that says how it may be read, and the audit in its row.
                ("holds-reading", self._OOD07_REL, ('"the cut-off holds".**', '"not decided".**'), "the cut-off holds"),
                ("holds-cut-off", self._OOD07_REL, ("**Recall at `5.5625`**", "**Recall at `5.0000`**"), "Recall at"),
                ("holds-no-recall-bar", self._OOD07_REL, ("at least `0.80` |", "none |"), "Recall at"),
                ("holds-no-margin", self._OOD07_REL, ("lower end above `-0.10`", "none"), "lower end above"),
                ("holds-no-accepted", self._OOD07_REL, ("| Accepted by OOD-04's checks |", "| Accepted |"), "Accepted by OOD-04"),
                ("holds-no-qwen", self._OOD07_REL, ("| Stored Qwen recall on the same sentences |", "| Another recall |"), "Stored Qwen recall"),
                ("holds-no-granite", self._OOD07_REL, ("| Granite, all `40` |", "| Another, all `40` |"), "Granite, all"),
                ("holds-granite-beside", self._OOD07_REL, ("beside and without a reading:** Granite's recall is `0.9079`", "with a reading:** Granite's recall is `0.9079`"), "beside and without a reading"),
                ("holds-granite-two-figures", self._OOD07_REL, ("Granite's recall is `0.9079`", "Granite's recall is `0.9279`"), "beside and without a reading"),
                ("holds-for-whom", self._OOD07_REL, ("The reading speaks for Gemma only", "The reading speaks for both"), "speaks for Gemma only"),
                ("holds-who-judged", self._OOD07_REL, ("No expert or operator judgment.", "The expert agreed."), "No expert or operator judgment"),
                ("holds-meaning", self._OOD07_REL, ("No one checked that a paraphrase keeps the meaning", "Every paraphrase was checked"), "No one checked"),
                ("holds-real-writers", self._OOD07_REL, ("Repetition that writers produce themselves stays open.", "Repetition is settled."), "writers produce themselves"),
                ("holds-candidate", self._OOD07_REL, ("`5.5625` stays the candidate for the fast layer of G-04.", "`5.5625` is in force."), "stays the candidate"),
                ("holds-no-audit", "docs/todo-01-experiments.md", ("D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-2`", "the D-023 audit is still to come"), "D-023 audit on"),
                ("holds-audit-failed", "docs/todo-01-experiments.md", ("D-023 audit on `claude-opus-5-5` `ready-with-nits`", "D-023 audit on `claude-opus-5-5` `changes-needed`"), "D-023 audit on"),
                ("holds-row-reading", "docs/todo-01-experiments.md", ('**"the cut-off holds"**', '**"not decided"**'), "the cut-off holds"),
                # MV-134: the end, its bars, what moves beside what does not, the width, who judged, and the audit in its row.
                ("labels-not-done", self._MV134_REL, ("`status: done`. Both labels are **measured** in both parts", "`status: done`. One label is **measured** in both parts"), "Outcome, from the stored result"),
                ("labels-no-bars", self._MV134_REL, ("same answer at least 0.90.", "no bar on the same answer."), "Bars for each reader"),
                ("labels-one-not-measured", self._MV134_REL, ("| 353 | 1.0000 | 348 | 0.9858 | measured |", "| 353 | 1.0000 | 348 | 0.9858 | not measured |"), "public"),
                ("labels-pooled", self._MV134_REL, ("Private and public are never pooled.", "Private and public are pooled."), "never pooled"),
                ("labels-no-agreed", self._MV134_REL, ("private sentences with an agreed role before and after", "private sentences"), "agreed role before and after"),
                ("labels-no-target", self._MV134_REL, ("the role target of 1,061 of the 6,037 private sentences changed", "some role targets changed"), "the role target of"),
                ("labels-what-moves", self._MV134_REL, ("**What moves is which sentences have one label:**", "**Little moves:**"), "What moves"),
                ("labels-no-table", self._MV134_REL, ("| private | split | 401 |", "| private | divided | 401 |"), "split"),
                ("labels-no-pairs", self._MV134_REL, ("204 are now split between another pair of roles", "some are now split differently"), "another pair"),
                ("labels-no-width", self._MV134_REL, ("On private text Gemma says yes on 36 %", "Gemma says yes on 36 %"), "On private text Gemma"),
                ("labels-training", self._MV134_REL, ("enter training as half yes, half no, and count in no evaluation", "are left out"), "half yes, half no"),
                ("labels-who-judged", self._MV134_REL, ("No person judged a label. Agreement is not correctness. Not a gate pass.", "A person judged every label."), "No person judged"),
                ("labels-trained", self._MV134_REL, ("nothing was trained here.", "a model was trained here."), "nothing was trained"),
                ("labels-no-audit", "docs/todo-09-corpus.md", ("D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-4`", "a D-023 audit follows"), "D-023 audit on"),
                ("labels-audit-failed", "docs/todo-09-corpus.md", ("D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-4`", "D-023 audit on `claude-opus-5-5` `needs-fix` `issuecomment-4`"), "D-023 audit on"),
                ("labels-row-end", "docs/todo-09-corpus.md", ("**both labels are measured in both parts", "**one label is measured in both parts"), "both labels are measured"),
                ("labels-row-no-width", "docs/todo-09-corpus.md", ("train as half yes, half no", "are dropped"), "where they differ train"),
                # MV-136: the end and its rule, the three conditions that failed, valid readings, who judged, the audit and the decision in its row.
                ("mark-no-end", self._MV136_REL, ("**Not added, and by D-162 dropped for good: no second wording, no second attempt.**", "**Not added for now.**"), "dropped for good"),
                ("mark-rule", self._MV136_REL, ("One holds and three fail:", "Two hold and two fail:"), "One holds and three fail"),
                ("mark-rule-changed", self._MV136_REL, ("No code, wording, bar or data was changed.", "One bar was changed."), "No code, wording, bar or data"),
                ("mark-kappa-holds", self._MV136_REL, ("| 3358 sentences both answered | no |", "| 3358 sentences both answered | yes |"), "Kappa of the two readers"),
                ("mark-beyond-holds", self._MV136_REL, ("| 84 sentences both readers mark | no |", "| 84 sentences both readers mark | yes |"), "from neither reader"),
                ("mark-share-holds", self._MV136_REL, ("| 3360 sentences of the sample | no |", "| 3360 sentences of the sample | yes |"), "The same sentences, of all"),
                ("mark-docs-fail", self._MV136_REL, ("| 10 | 10 | 40 documents | yes |", "| 10 | 10 | 40 documents | no |"), "Documents they stand in"),
                ("mark-not-valid", self._MV136_REL, ("| mark, qwen | 3360 of 3360 | 1.0000 | 310 | 310 | 1.0000 | 310 | 1.0000 | yes |", "| mark, qwen | 3360 of 3360 | 1.0000 | 310 | 310 | 1.0000 | 310 | 1.0000 | no |"), "mark, qwen"),
                ("mark-no-yes", self._MV136_REL, ("| all | gemma | 3358 | 288 |", "| any | gemma | 3358 | 288 |"), "gemma"),
                ("mark-who-judged", self._MV136_REL, ("No person judged a sentence, and two models can agree and both be wrong.", "A person judged every sentence."), "No person judged a sentence"),
                ("mark-no-audit", "docs/todo-09-corpus.md", ("D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-6`", "a D-023 audit follows"), "D-023 audit on"),
                ("mark-audit-failed", "docs/todo-09-corpus.md", ("D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-6`", "D-023 audit on `claude-opus-5-5` `needs-fix` `issuecomment-6`"), "D-023 audit on"),
                ("mark-row-end", "docs/todo-09-corpus.md", ("**done: the mark is not added**", "**done: the mark is added**"), "the mark is not added"),
                ("mark-row-conditions", "docs/todo-09-corpus.md", ("three of D-162's four conditions fail", "two of D-162's four conditions fail"), "four conditions fail"),
                ("mark-no-decision", "docs/todo-09-corpus.md", ("**D-165** drops the mark for good", "A decision follows"), "drops the mark for good"),
                ("mark-no-idea", "docs/decisions.md", ("The limitation idea goes on in another form", "The limitation idea is given up"), "goes on in another form"),
                ("mark-idea-mark", "docs/decisions.md", ("`states_a_limitation` stays dropped.", "`states_a_limitation` is taken up again."), "stays dropped"),
                ("mark-no-answers", "docs/decisions.md", ("the operator's page answers decide whether it runs at all", "it runs tomorrow"), "page answers decide"),
                # MV-130: the end, valid readings, what failed at both levels, how it may be read, and the audit in its row.
                ("grounds-no-end", self._MV130_REL, ("- **The end, `no_shared_definition`, in", "- **The end, `window`, in"), "no_shared_definition"),
                ("grounds-changed", self._MV130_REL, ("No pinned file, command, wording or bar was changed.", "One bar was changed."), "No pinned file"),
                ("grounds-answered", self._MV130_REL, ("| 0.9862 | 1.0000 | 0.9972 | 1.0000 |", "| 0.9862, **missed** | 1.0000 | 0.9972 | 1.0000 |"), "Claims answered"),
                ("grounds-kappa-holds", self._MV130_REL, ("| the same | 0.3763, **missed** |", "| the same | 0.3763 |"), "Kappa of the two readers"),
                ("grounds-low-holds", self._MV130_REL, ("| the same | 0.2464, **missed** |", "| the same | 0.2464 |"), "Its lower end"),
                ("grounds-no-level", self._MV130_REL, ("| paragraph | all | 363 | 40 | 362 | 270 |", "| paragraph | any | 363 | 40 | 362 | 270 |"), "paragraph"),
                ("grounds-not-stated", self._MV130_REL, ("It does not say that the claims lack grounds", "It says that the claims lack grounds"), "lack grounds"),
                ("grounds-who-judged", self._MV130_REL, ("No person judged a claim or its grounds.", "A person judged every claim."), "No person judged a claim"),
                ("grounds-window", self._MV130_REL, ("No widening window is built.", "A widening window is built."), "No widening window"),
                ("grounds-no-audit", "docs/todo-09-corpus.md", ("D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-8`", "a D-023 audit follows"), "D-023 audit on"),
                ("grounds-audit-failed", "docs/todo-09-corpus.md", ("`ready-with-nits` `issuecomment-8`", "`needs-fix` `issuecomment-8`"), "D-023 audit on"),
                ("grounds-audit-no-id", "docs/todo-09-corpus.md", ("`ready-with-nits` `issuecomment-8`", "`ready-with-nits`"), "D-023 audit on"),
                ("grounds-row-end", "docs/todo-09-corpus.md", ("**the end is `no_shared_definition`.**", "**the end is `window`.**"), "the end is"),
                ("grounds-row-limit", "docs/todo-09-corpus.md", ("This does not say that the claims lack grounds;", "The claims lack grounds;"), "lack grounds"),
                # MV-137: both arms in both tasks, what "keeps" means, the population, who labelled, a candidate only, the audit in its row.
                ("short-meaning", self._MV137_REL, ("It does not mean that nothing is lost.", "Nothing is lost."), "nothing is lost"),
                ("short-loses", self._MV137_REL, ("| `-0.0161` to `0.0381` | **keeps the role** |", "| `-0.0161` to `0.0381` | **not decided** |"), "D128"),
                ("short-longer-loses", self._MV137_REL, ("| `-0.0027` to `0.0029` | **keeps the role** |", "| `-0.0027` to `0.0029` | **loses the role** |"), "D256"),
                ("short-size", self._MV137_REL, ("The smallest is D128, so `128` dimensions are the candidate size", "The smallest is D128, and nothing follows"), "The smallest is D128"),
                ("short-components", self._MV137_REL, ("principal components of C, fitted in each fold on its training documents alone", "numbers of C"), "principal components"),
                ("short-refitted", self._MV137_REL, ("nothing was fitted or evaluated again after it.", "two arms were fitted again after it."), "evaluated again"),
                ("short-index", self._MV137_REL, ("It is a candidate. This run does not build or change an index.", "The index is changed."), "It is a candidate"),
                ("short-who-judged", self._MV137_REL, ("**No label was checked by a person.**", "**A person checked every label.**"), "checked by a person"),
                ("short-gate", self._MV137_REL, ("Not a pass of G-03 or of any other gate; no flag, gate or default changes.", "A pass of G-03."), "Not a pass of G-03"),
                ("short-no-audit", "docs/todo-09-corpus.md", ("D-023 audit on `claude-opus-5-5` `ready-with-nits` `issuecomment-10`", "a D-023 audit follows"), "D-023 audit on"),
                ("short-audit-failed", "docs/todo-09-corpus.md", ("`ready-with-nits` `issuecomment-10`", "`blocked` `issuecomment-10`"), "D-023 audit on"),
                ("short-row-meaning", "docs/todo-09-corpus.md", ("rules out a loss of `0.03`, not every loss", "rules out every loss"), "not every loss"),
                ("short-row-end", "docs/todo-09-corpus.md", ("**both arms keep the role on both tasks, so", "**one arm keeps the role, so"), "both arms keep"),
                ("short-row-index", "docs/todo-09-corpus.md", ("no index is built or changed.", "the index is changed."), "no index is built"),
                # OOD-08: the end, that it is not "no gain", whose labels, where the model could help, the audit in its row.
                ("band-no-end", self._OOD08_REL, ('"no gain shown" (end d).**', '"the band earns its place" (end c).**'), "no gain shown"),
                ("band-end-table", self._OOD08_REL, ("| **d** | **no gain shown** | otherwise | | **yes** |", "| **d** | **no gain shown** | otherwise | | no |"), "otherwise"),
                ("band-not-no-gain", self._OOD08_REL, ('## 1. "No gain shown" is not "no gain"', "## 1. There is no gain"), "No gain shown"),
                ("band-errors", self._OOD08_REL, ("The band holds only `11` of F's `28` errors", "The band holds most errors"), "The band holds only"),
                ("band-labels", self._OOD08_REL, ("The labels are machine-made or assumed:", "The labels are checked:"), "machine-made or assumed"),
                ("band-gate", self._OOD08_REL, ("Not a `G-04` pass; no flag or default changes.", "A `G-04` pass."), "G-04"),
                ("band-candidate", self._OOD08_REL, ("is the fast score alone at `5.5625`", "is the band"), "the fast score alone at"),
                ("band-no-audit", "docs/todo-01-experiments.md", ("D-023 audit on `claude-opus-5-5` `issuecomment-12`", "a D-023 audit follows"), "D-023 audit on"),
                ("band-audit-open", "docs/todo-01-experiments.md", ("applied, second look `ready`;", "second look to come;"), "second look"),
                ("band-audit-failed", "docs/todo-01-experiments.md", ("second look `ready`;", "second look `needs-fix`;"), "second look"),
                ("band-audit-blocking", "docs/todo-01-experiments.md", ("`issuecomment-12`, `0` blocking", "`issuecomment-12`, `1` blocking"), "D-023 audit on"),
                ("band-row-end", "docs/todo-01-experiments.md", ('**"no gain shown" (end d).**', '**"the band harms" (end b).**'), "no gain shown"),
                ("band-row-who", "docs/todo-01-experiments.md", ("LLM-built labels, no person judged a pair, not a G-04 pass.", "A person judged the pairs."), "no person judged a pair"),
                # MV-138: reading, collapsed models, leads to, limits, and the audit in its row.
                ("cutoff-reading", self._MV138_REL, ("| **Reading** | **the promise does not carry over** |", "| **Reading** | **the promise carries over** |"), "the promise does not carry over"),
                ("cutoff-collapsed", self._MV138_REL, ("Two of the 15 models — fold 0 seed 1 (`0.6402`) and fold 2 seed 3 (`0.3772`)", "All 15 models sit together"), "fold 0 seed 1"),
                ("cutoff-leads", self._MV138_REL, ("candidate for being shown only after the slow layer confirms it, and this is named to the operator with G-04.", "the cut-off is the candidate."), "slow layer confirms it"),
                ("cutoff-no-person", self._MV138_REL, ("no person checked a label, it is no gate pass", "a person checked every label"), "no person checked a label"),
                ("cutoff-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-14`", "a D-023 audit follows"), "D-023"),
                ("cutoff-row-reading", "docs/todo-09-corpus.md", ("**the promise does not carry over**", "**the promise carries over**"), "the promise does not carry over"),
                # MV-135: step 2 readings, 2/17 collapse, step 3 verdicts, no unseen-text quality caveat, and both audits in its row.
                ("retrain-role", self._MV135_STEP2_REL, ("| Role | **no clear difference** |", "| Role | **worse** |"), "no clear difference"),
                ("retrain-marks", self._MV135_STEP2_REL, ("| Seven kept marks | **uncertain** |", "| Seven kept marks | **harmed** |"), "uncertain"),
                ("retrain-head", self._MV135_STEP2_REL, ("| New head `states_own_conclusion` | **usable** |", "| New head `states_own_conclusion` | **weak** |"), "usable"),
                ("retrain-collapse", self._MV135_STEP2_REL, ("Two of the 17 models failed on unseen text, and the readings use both", "No model failed on unseen text"), "Two of the"),
                ("prod-caveat", self._MV135_REL, ("No figure here estimates quality on new text", "Quality on new text is estimated here"), "No figure here estimates quality on new text"),
                ("prod-no-person", self._MV135_REL, ("No person judged a sentence", "A person judged every sentence"), "No person judged a sentence"),
                ("retrain-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-15`", "a D-023 audit follows"), "D-023"),
                ("prod-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-16`", "a D-023 audit follows"), "D-023"),
                ("prod-row-mv141", "docs/todo-09-corpus.md", ("checked on public text in `MV-141` / D-171", "checked on private text"), "MV-141"),
                # MV-141: verdict, leads to, disclaimers, and audit in its row.
                ("mv141-verdict", self._MV141_REL, ("- **Observed verdict:** **`no_collapse_detected`**", "- **Observed verdict:** **`collapsed_on_public`**"), "no_collapse_detected"),
                ("mv141-leads", self._MV141_REL, ("checkpoint is cleared for rebuilding MV-123 (PR #1655) step 1 freeze (still never running test_half without operator authorization)", "checkpoint is blocked"), "rebuilding MV-123"),
                ("mv141-no-person", self._MV141_REL, ("No person judged a sentence", "A person judged every sentence"), "No person judged a sentence"),
                ("mv141-public-only", self._MV141_REL, ("Public text only", "Private text included"), "Public text only"),
                ("mv141-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-18`", "a D-023 audit follows"), "D-023"),
                ("mv141-row-verdict", "docs/todo-09-corpus.md", ("verdict **`no_collapse_detected`**", "verdict **`collapsed_on_public`**"), "no_collapse_detected"),
                # MV-131 Part 2b: verdict, disclaimers, forced-finds, audit, and terminal stop in its row.
                ("mv131-verdict", self._MV131_REL, ("- **Frozen verdict (`outcome`):** `judge_not_admitted`", "- **Frozen verdict (`outcome`):** `hierarchy_gains`"), "judge_not_admitted"),
                ("mv131-no-person", self._MV131_REL, ("No person (neither expert nor operator) judged any sentence or paragraph.", "A person judged every paragraph."), "judged any sentence or paragraph"),
                ("mv131-not-gate", self._MV131_REL, ("Not a gate pass.", "This passes G-05."), "Not a gate pass"),
                ("mv131-ff-safe", self._MV131_REL, ("Overall `forced_finds_safe`: **`true`**.", "Overall `forced_finds_safe`: **`false`**."), "forced_finds_safe"),
                ("mv131-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready-with-nits` `issuecomment-24`", "a D-023 audit follows"), "D-023"),
                ("mv131-row-verdict", "docs/todo-09-corpus.md", ("**verdict `judge_not_admitted` (closes `MV-131` per D-175 terminal one-attempt rule, no further judge retries).**", "**verdict `hierarchy_gains`.**"), "judge_not_admitted"),
                ("mv131-row-synth", "docs/todo-09-corpus.md", ("`synthetic_below_0.85`", "`repeat_below_0.85`"), "synthetic_below_0"),
                # MV-142 Step 2: three frozen verdicts, disclaimers, and audit in its row.
                ("mv142-placement-verdict", self._MV142_REL, ("- **`placement_verdict`:** **`placement_holds_and_transfers`**", "- **`placement_verdict`:** **`placement_not_shown`**"), "placement_holds_and_transfers"),
                ("mv142-transfer-verdict", self._MV142_REL, ("- **`student_structure_transfer`:** **`student_preserves_structure`**", "- **`student_structure_transfer`:** **`student_loses_structure`**"), "student_preserves_structure"),
                ("mv142-structure-verdict", self._MV142_REL, ("- **`structure_verdict`:** **`stickiness_or_position_only`**", "- **`structure_verdict`:** **`order_beyond_stickiness_holds`**"), "stickiness_or_position_only"),
                ("mv142-no-person", self._MV142_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv142-not-g05", self._MV142_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv142-unwired", self._MV142_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv142-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-26`", "a D-023 audit follows"), "D-023"),
                ("mv142-row-verdict", "docs/todo-09-corpus.md", ("**`placement_verdict = placement_holds_and_transfers`**", "**`placement_verdict = placement_not_shown`**"), "placement_holds_and_transfers"),
                # MV-143 Step 2: three frozen verdicts, disclaimers, and audit in its row.
                ("mv143-marks-verdict", self._MV143_REL, ("- **`marks_over_roles_verdict`:** **`no_clear_mark_gain`**", "- **`marks_over_roles_verdict`:** **`marks_improve_placement`**"), "no_clear_mark_gain"),
                ("mv143-hybrid-verdict", self._MV143_REL, ("- **`hybrid_over_bge_verdict`:** **`no_gain_over_bge`**", "- **`hybrid_over_bge_verdict`:** **`d161_improves_over_bge`**"), "no_gain_over_bge"),
                ("mv143-bge-verdict", self._MV143_REL, ("- **`bge_baseline_verdict`:** **`bge_holds_and_transfers`**", "- **`bge_baseline_verdict`:** **`bge_not_shown`**"), "bge_holds_and_transfers"),
                ("mv143-no-person", self._MV143_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv143-not-g05", self._MV143_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv143-unwired", self._MV143_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv143-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-28`", "a D-023 audit follows"), "D-023"),
                ("mv143-row-verdict", "docs/todo-09-corpus.md", ("**`marks_over_roles_verdict = no_clear_mark_gain`**", "**`marks_over_roles_verdict = marks_improve_placement`**"), "no_clear_mark_gain"),
                # MV-144 Step 2: three frozen verdicts, disclaimers, and audit in its row.
                ("mv144-centered-verdict", self._MV144_REL, ("- **`centered_over_raw_verdict`:** **`centering_improves_placement`**", "- **`centered_over_raw_verdict`:** **`no_clear_centering_gain`**"), "centering_improves_placement"),
                ("mv144-pca128-verdict", self._MV144_REL, ("- **`pca128_preservation_verdict`:** **`pca128_inconclusive`**", "- **`pca128_preservation_verdict`:** **`pca128_preserves_centered`**"), "pca128_inconclusive"),
                ("mv144-hybrid-verdict", self._MV144_REL, ("- **`hybrid_over_centered_verdict`:** **`partial_hybrid_gain`**", "- **`hybrid_over_centered_verdict`:** **`no_gain_over_centered`**"), "partial_hybrid_gain"),
                ("mv144-no-person", self._MV144_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv144-not-g05", self._MV144_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv144-unwired", self._MV144_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv144-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-30`", "a D-023 audit follows"), "D-023"),
                ("mv144-row-verdict", "docs/todo-09-corpus.md", ("**`centered_over_raw_verdict = centering_improves_placement`**", "**`centered_over_raw_verdict = no_clear_centering_gain`**"), "centering_improves_placement"),
                # MV-145 Step 2: three frozen verdicts, disclaimers, and audit in its row.
                ("mv145-centered-verdict", self._MV145_REL, ("- **`centered_margin_verdict`:** **`centering_improves_flagging`**", "- **`centered_margin_verdict`:** **`no_clear_centering_flagging_gain`**"), "centering_improves_flagging"),
                ("mv145-fast-verdict", self._MV145_REL, ("- **`fast_oof_over_centered_verdict`:** **`fast_oof_improves_flagging`**", "- **`fast_oof_over_centered_verdict`:** **`no_gain_over_centered_margin`**"), "fast_oof_improves_flagging"),
                ("mv145-bar-verdict", self._MV145_REL, ("- **`fast_operational_bar_verdict`:** **`fast_insufficient_for_funnel`**", "- **`fast_operational_bar_verdict`:** **`fast_clears_g05_bar`**"), "fast_insufficient_for_funnel"),
                ("mv145-no-person", self._MV145_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv145-not-g05", self._MV145_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv145-unwired", self._MV145_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv145-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-32`", "a D-023 audit follows"), "D-023"),
                ("mv145-row-verdict", "docs/todo-09-corpus.md", ("**`centered_margin_verdict = centering_improves_flagging`**", "**`centered_margin_verdict = no_clear_centering_flagging_gain`**"), "centering_improves_flagging"),
                # MV-146 Step 2: two frozen verdicts, disclaimers, and audit in its row.
                ("mv146-validity-verdict", self._MV146_REL, ("- **`reader_validity_verdict`:** **`neither_reader_valid`**", "- **`reader_validity_verdict`:** **`both_readers_valid`**"), "neither_reader_valid"),
                ("mv146-bar-verdict", self._MV146_REL, ("- **`slow_operational_bar_verdict`:** **`not_measured`**", "- **`slow_operational_bar_verdict`:** **`slow_clears_g05_bar`**"), "not_measured"),
                ("mv146-no-person", self._MV146_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv146-not-g05", self._MV146_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv146-unwired", self._MV146_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv146-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-34`", "a D-023 audit follows"), "D-023"),
                ("mv146-row-verdict", "docs/todo-09-corpus.md", ("**`reader_validity_verdict = neither_reader_valid`**", "**`reader_validity_verdict = both_readers_valid`**"), "neither_reader_valid"),
                # MV-147 Step 2: two frozen verdicts, disclaimers, and audit in its row.
                ("mv147-validity-verdict", self._MV147_REL, ("- **`verifier_validity_verdict`:** **`both_verifiers_valid`**", "- **`verifier_validity_verdict`:** **`neither_verifier_valid`**"), "both_verifiers_valid"),
                ("mv147-bar-verdict", self._MV147_REL, ("- **`two_layer_operational_bar_verdict`:** **`two_layer_insufficient_for_g05`**", "- **`two_layer_operational_bar_verdict`:** **`two_layer_clears_g05_bar`**"), "two_layer_insufficient_for_g05"),
                ("mv147-no-person", self._MV147_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv147-not-g05", self._MV147_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv147-unwired", self._MV147_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv147-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-36`", "a D-023 audit follows"), "D-023"),
                ("mv147-row-verdict", "docs/todo-09-corpus.md", ("**`verifier_validity_verdict = both_verifiers_valid`**", "**`verifier_validity_verdict = neither_verifier_valid`**"), "both_verifiers_valid"),
                # MV-148 Step 2: two frozen verdicts, disclaimers, and audit in its row.
                ("mv148-gain-verdict", self._MV148_REL, ("- **`local_coherence_over_mv145_verdict`:** **`partial_local_coherence_gain`**", "- **`local_coherence_over_mv145_verdict`:** **`no_gain_over_mv145`**"), "partial_local_coherence_gain"),
                ("mv148-bar-verdict", self._MV148_REL, ("- **`proposer_operational_bar_verdict`:** **`proposer_still_insufficient`**", "- **`proposer_operational_bar_verdict`:** **`fast_clears_g05_bar`**"), "proposer_still_insufficient"),
                ("mv148-no-person", self._MV148_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv148-not-g05", self._MV148_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv148-unwired", self._MV148_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv148-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-38`", "a D-023 audit follows"), "D-023"),
                ("mv148-row-verdict", "docs/todo-09-corpus.md", ("**`local_coherence_over_mv145_verdict = partial_local_coherence_gain`**", "**`local_coherence_over_mv145_verdict = no_gain_over_mv145`**"), "partial_local_coherence_gain"),
                # MV-139 / MV-140 closure: basis, D-168 outcome, and row closure.
                ("mv139-outcome", self._MV139_REL, ("**MV-140 closes without a run.**", "**MV-140 proceeds to a run.**"), "MV-140 closes without a run"),
                ("mv139-basis", self._MV139_REL, ("one person, a chosen sample", "ten people, a random sample"), "one person, a chosen sample"),
                ("mv139-sole-label", self._MV139_REL, ("The role `state_limitation_or_caveat` stays the only place where the scheme holds limitations.", "A new mark was added."), "state_limitation_or_caveat"),
                # MV-149 Step 2: two frozen verdicts, disclaimers, and audit in its row.
                ("mv149-validity-verdict", self._MV149_REL, ("- **`verifier_validity_verdict`:** **`both_verifiers_valid`**", "- **`verifier_validity_verdict`:** **`neither_verifier_valid`**"), "both_verifiers_valid"),
                ("mv149-bar-verdict", self._MV149_REL, ("- **`two_layer_graded_operational_verdict`:** **`graded_two_layer_insufficient_for_g05`**", "- **`two_layer_graded_operational_verdict`:** **`graded_two_layer_clears_g05_bar`**"), "graded_two_layer_insufficient_for_g05"),
                ("mv149-no-person", self._MV149_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv149-not-g05", self._MV149_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv149-unwired", self._MV149_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv149-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-40`", "a D-023 audit follows"), "D-023"),
                ("mv149-row-verdict", "docs/todo-09-corpus.md", ("**`verifier_validity_verdict = both_verifiers_valid`**", "**`verifier_validity_verdict = neither_verifier_valid`**"), "both_verifiers_valid"),
                # MV-150 Step 2: two frozen verdicts, disclaimers, and audit in its row.
                ("mv150-validity-verdict", self._MV150_REL, ("- **`verifier_validity_verdict`:** **`neither_verifier_valid`**", "- **`verifier_validity_verdict`:** **`both_verifiers_valid`**"), "neither_verifier_valid"),
                ("mv150-bar-verdict", self._MV150_REL, ("- **`listwise_two_layer_operational_verdict`:** **`not_measured`**", "- **`listwise_two_layer_operational_verdict`:** **`listwise_two_layer_clears_g05_bar`**"), "not_measured"),
                ("mv150-no-person", self._MV150_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv150-not-g05", self._MV150_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv150-unwired", self._MV150_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv150-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `issuecomment-42`", "a D-023 audit follows"), "D-023"),
                ("mv150-row-verdict", "docs/todo-09-corpus.md", ("**`verifier_validity_verdict = neither_verifier_valid`**", "**`verifier_validity_verdict = both_verifiers_valid`**"), "neither_verifier_valid"),
                # MV-151 Step 2: frozen verdict, disclaimers, and audit in its row.
                ("mv151-verdict", self._MV151_REL, ("- **`xenc_operational_verdict`:** **`xenc_insufficient_for_g05`**", "- **`xenc_operational_verdict`:** **`xenc_clears_g05_bar`**"), "xenc_insufficient_for_g05"),
                ("mv151-no-person", self._MV151_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv151-not-g05", self._MV151_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv151-unwired", self._MV151_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv151-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0`", "a D-023 audit follows"), "D-023"),
                ("mv151-row-verdict", "docs/todo-09-corpus.md", ("**`xenc_operational_verdict = xenc_insufficient_for_g05`**", "**`xenc_operational_verdict = xenc_clears_g05_bar`**"), "xenc_insufficient_for_g05"),
                # MV-152 Step 2: frozen verdict, disclaimers, and audit in its row.
                ("mv152-verdict", self._MV152_REL, ("- **`comp_xenc_operational_verdict`:** **`comp_xenc_insufficient_close_synthetic_placement`**", "- **`comp_xenc_operational_verdict`:** **`comp_xenc_clears_g05_bar`**"), "comp_xenc_insufficient_close_synthetic_placement"),
                ("mv152-no-person", self._MV152_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv152-not-g05", self._MV152_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv152-unwired", self._MV152_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv152-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0`, `321/321`", "a D-023 audit follows, `321/321`"), "D-023"),
                ("mv152-row-verdict", "docs/todo-09-corpus.md", ("**`comp_xenc_operational_verdict = comp_xenc_insufficient_close_synthetic_placement`**", "**`comp_xenc_operational_verdict = comp_xenc_clears_g05_bar`**"), "comp_xenc_insufficient_close_synthetic_placement"),
                # MV-153 Step 2: frozen verdicts, disclaimers, and audit in its row.
                ("mv153-op-verdict", self._MV153_REL, ("| `missing_move_g05_operational_verdict` | `missing_move_insufficient_for_g05` |", "| `missing_move_g05_operational_verdict` | `clears_g05_missing_move_bar` |"), "missing_move_insufficient_for_g05"),
                ("mv153-topic-verdict", self._MV153_REL, ("| `missing_move_beyond_topic_verdict` | `d161_moves_add_beyond_topic` |", "| `missing_move_beyond_topic_verdict` | `d161_moves_marginal_or_redundant_vs_topic` |"), "d161_moves_add_beyond_topic"),
                ("mv153-no-person", self._MV153_REL, ("**No person judged a sentence**", "**A person judged every sentence**"), "No person judged a sentence"),
                ("mv153-not-g05", self._MV153_REL, ("**not a `G-05` pass**", "**passes `G-05`**"), "not a `G-05` pass"),
                ("mv153-unwired", self._MV153_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv153-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0` `issuecomment-48`", "a D-023 audit follows `issuecomment-48`"), "D-023"),
                ("mv153-row-op-verdict", "docs/todo-09-corpus.md", ("**`missing_move_g05_operational_verdict = missing_move_insufficient_for_g05`**", "**`missing_move_g05_operational_verdict = clears_g05_missing_move_bar`**"), "missing_move_insufficient_for_g05"),
                ("mv153-row-topic-verdict", "docs/todo-09-corpus.md", ("**`missing_move_beyond_topic_verdict = d161_moves_add_beyond_topic`**", "**`missing_move_beyond_topic_verdict = d161_moves_marginal_or_redundant_vs_topic`**"), "d161_moves_add_beyond_topic"),
                # MV-154 Step 2: frozen verdict, no operator page, disclaimers, and audit in its row.
                ("mv154-verdict", self._MV154_REL, ("| **`verdict`** | **`definition_below_agreement_bar`** | — |", "| **`verdict`** | **`definition_agreed_and_adds_beyond_role`** | — |"), "definition_below_agreement_bar"),
                ("mv154-trigger-page", self._MV154_REL, ("| **`trigger_operator_page`** | **`false`** | no conditional operator review page built |", "| **`trigger_operator_page`** | **`true`** | built |"), "trigger_operator_page"),
                ("mv154-no-person", self._MV154_REL, ("**No person judged a held-out sentence**", "**A person judged every held-out sentence**"), "No person judged a held-out sentence"),
                ("mv154-unwired", self._MV154_REL, ("**unwired by design**", "**wired live**"), "unwired by design"),
                ("mv154-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0` `issuecomment-49`", "a D-023 audit follows `issuecomment-49`"), "D-023"),
                ("mv154-row-verdict", "docs/todo-09-corpus.md", ("**`verdict = definition_below_agreement_bar` (`trigger_operator_page = false`)**", "**`verdict = definition_agreed_and_adds_beyond_role` (`trigger_operator_page = true`)**"), "definition_below_agreement_bar"),
                # MV-123 Step 2: missing verdicts, read_sentences_score_higher tampered, missing disclaimers, missing audit, row verdict tampered.
                ("mv123-verdict", self._MV123_REL, ("| **`primary`** (official) | `ood_teachers_reliable` | `strong_ood_generalization` | `all_7_passing_marks_generalize` | **`false`** | 1348 |", "| **`primary`** (official) | `ood_teachers_reliable` | `weak_ood_generalization` | `all_7_passing_marks_generalize` | **`false`** | 1348 |"), "strong_ood_generalization"),
                ("mv123-read-higher", self._MV123_REL, ("| **`primary`** (official) | `ood_teachers_reliable` | `strong_ood_generalization` | `all_7_passing_marks_generalize` | **`false`** | 1348 |", "| **`primary`** (official) | `ood_teachers_reliable` | `strong_ood_generalization` | `all_7_passing_marks_generalize` | **`true`** | 1348 |"), "false"),
                ("mv123-no-expert", self._MV123_REL, ("**no expert or operator judged a label**", "**an expert judged every label**"), "no expert or operator judged a label"),
                ("mv123-unwired", self._MV123_REL, ("**unwired by design**; **no flag, gate, or default was changed**", "**wired live**; **flag changed**"), "unwired by design"),
                ("mv123-no-audit", "docs/todo-09-corpus.md", ("D-023 clean-room audit on `gemini-4-neon-medium` `ready` `0/0/0` `issuecomment-50`", "a D-023 audit follows `issuecomment-50`"), "D-023"),
                ("mv123-row-read-higher", "docs/todo-09-corpus.md", ("(**`read_sentences_score_higher = false`**)", "(**`read_sentences_score_higher = true`**)"), "read_sentences_score_higher = false"),
                ("place-flag", self._BM09_REL, ("No flag, gate or default changes", "One default changes"), "No flag, gate or default changes"),
            ):
                with self.subTest(missing_figure=label):
                    message = failing_build(label, lambda repo, rel=rel, pair=pair: self._mutate(repo, rel, (pair,)))
                    self.assertIn(rel, message)
                    self.assertIn("wanted a line matching", message)
                    self.assertIn(wanted, message)

            # 4b) A record that contradicts itself (finding 2 of the review of PR #1687): the words of the
            #     sentence hold for a repeat check that reached its bar, so one under it stops the build.
            def repeats(equal: int):
                return lambda repo: self._mutate(
                    repo, self._MV133_REL, (("In the repeat check 57 of 60 votes were equal", f"In the repeat check {equal} of 60 votes were equal"),)
                )

            message = failing_build("repeat-under-bar", repeats(52))
            self.assertIn(self._MV133_REL, message)
            self.assertIn("wanted a repeat check that reached its bar of 53", message)
            self.assertIn("52 of 60", message)
            repo = _copy_fixture(tmp_path / "repo-repeat-at-bar")
            repeats(53)(repo)
            with self._wide(43):  # MV-133 has a sentence of its own there
                _res, page = self._build(repo, tmp_path / "out-repeat-at-bar")
            self.assertIn("53 of 60 votes were the same (bar ≥ 53)", page)

            # BM-02 in the same way: a figure that does not fit the reading beside it.
            for label, pair, found in (
                ("auc-under-bar", ("| `0.8785` | `0.8578` to", "| `0.7785` | `0.7578` to"), "0.7785"),
                ("interval-under-start", ("| `0.8893` | `0.8704` to", "| `0.8893` | `0.7404` to"), "0.7404"),
                ("evidence-found", ("| `0.0050` | `-0.0211` to", "| `0.0650` | `0.0211` to"), "0.0650"),
            ):
                with self.subTest(contradiction=label):
                    message = failing_build(label, lambda repo, pair=pair: self._mutate(repo, self._BM02_REL, (pair,)))
                    self.assertIn(self._BM02_REL, message)
                    self.assertIn("that fit its two readings", message)
                    self.assertIn(found, message)

            # BM-06 and BM-07: a difference, an interval or a baseline that does not fit the reading beside it.
            for label, rel, pair, found in (
                ("encoder-better", self._BM06_REL, ("| `0.5622` | `0.5794` | `-0.0172` | `-0.0362` to `0.0026` |", "| `0.6222` | `0.5794` | `0.0428` | `0.0238` to `0.0626` |"), "0.0428"),
                ("encoder-sum", self._BM06_REL, ("| `0.5776` | `0.5794` | `-0.0018` |", "| `0.5776` | `0.5794` | `-0.0118` |"), "-0.0118"),
                ("encoder-baselines", self._BM06_REL, ("| `0.4443` | `0.4744` | `-0.0301` |", "| `0.4443` | `0.4743` | `-0.0300` |"), "0.4743"),
                ("encoder-worse", self._BM06_REL, ("`-0.0362` to `0.0026`", "`-0.0362` to `-0.0026`"), "-0.0026"),
                ("context-gain-under-bar", self._BM07_REL, ("| `0.5093` | `0.4744` | `0.0349` |", "| `0.4995` | `0.4744` | `0.0251` |"), "0.0251"),
                ("context-gain-unsure", self._BM07_REL, ("`0.0231` to `0.0478`", "`-0.0031` to `0.0478`"), "-0.0031"),
                ("context-no-fall", self._BM07_REL, ("`-0.0581` to `-0.0234`", "`-0.0581` to `0.0034`"), "0.0034"),
                # An interval that does not hold its own difference (finding 2 of the review of PR #1698).
                ("context-above-its-difference", self._BM07_REL, ("`0.0231` to `0.0478`", "`0.0731` to `0.0478`"), "0.0731"),
                ("context-below-its-difference", self._BM07_REL, ("`0.0231` to `0.0478`", "`0.0231` to `0.0341`"), "0.0341"),
                ("transform-better", self._BM08_REL, ("| `0.6166` | `0.6329` | `-0.0163` | `-0.0276` to `-0.0057` |", "| `0.6766` | `0.6329` | `0.0437` | `0.0324` to `0.0543` |"), "0.0437"),
                ("transform-sum", self._BM08_REL, ("| T | `0.4543` | `0.4744` | `-0.0201` |", "| T | `0.4643` | `0.4744` | `-0.0201` |"), "0.4643"),
                ("transform-baselines", self._BM08_REL, ("| D128 | `0.4758` | `0.4744` |", "| D128 | `0.4758` | `0.4745` |"), "0.4745"),
                ("shorter-at-the-bar", self._BM08_REL, ("`-0.0105` to `-0.0022`", "`-0.0300` to `-0.0022`"), "-0.0300"),
                ("shorter-outside-its-interval", self._BM08_REL, ("`-0.0098` to `0.0066`", "`0.0008` to `0.0066`"), "0.0008"),
                ("shorter-two-bars", self._BM08_REL, ("a loss of `0.03` or more is ruled out by the interval", "a loss of `0.02` or more is ruled out by the interval"), "0.02"),
                ("place-better", self._BM09_REL, ("| `0.5397` | `0.5621` | `-0.0224` | `-0.0310` to `-0.0132` |", "| `0.6000` | `0.5621` | `0.0379` | `0.0310` to `0.0432` |"), "0.0379"),
                ("place-sum", self._BM09_REL, ("| `0.5397` | `0.5621` | `-0.0224` | `-0.0310`", "| `0.5497` | `0.5621` | `-0.0224` | `-0.0310`"), "0.5497"),
                ("place-outside-its-interval", self._BM09_REL, ("`-0.0310` to `-0.0132` | **no", "`-0.0210` to `-0.0132` | **no"), "-0.0210"),
                ("encoder-above-its-difference", self._BM06_REL, ("`-0.0203` to `0.0159`", "`-0.0011` to `0.0159`"), "-0.0011"),
            ):
                with self.subTest(contradiction=label):
                    message = failing_build(label, lambda repo, rel=rel, pair=pair: self._mutate(repo, rel, (pair,)))
                    self.assertIn(rel, message)
                    self.assertIn("wanted figures", message)
                    self.assertIn(found, message)

            # OOD-07: a figure that does not fit the reading's own rule, its counts, its interval or its row.
            for label, rel, pair, found in (
                ("recall-under-bar", self._OOD07_REL, ("**`0.9375`** (`225` of `240`)", "**`0.7917`** (`190` of `240`)"), "0.7917"),
                ("recall-counts", self._OOD07_REL, ("**`0.9375`** (`225` of `240`)", "**`0.9375`** (`215` of `240`)"), "215 of 240"),
                ("recall-too-few", self._OOD07_REL, ("| `240` of `240` | none |", "| `190` of `240` | none |"), "0.9375"),
                ("margin-crossed", self._OOD07_REL, ("**`-0.01875`** | `-0.0500` to", "**`-0.01875`** | `-0.1100` to"), "-0.1100"),
                ("gap-sum", self._OOD07_REL, ("**`-0.01875`**", "**`-0.02875`**"), "-0.02875"),
                ("gap-outside-its-interval", self._OOD07_REL, ("`-0.0500` to `0.0125` | lower end", "`-0.0100` to `0.0125` | lower end"), "-0.0100"),
                ("granite-not-lower", self._OOD07_REL, ("| `-0.0481` | `-0.0816` to `-0.0126` |", "| `-0.0481` | `-0.0816` to `0.0126` |"), "0.0126"),
                ("granite-sum", self._OOD07_REL, ("| `-0.0481` | `-0.0816` to `-0.0126` |", "| `-0.0281` | `-0.0816` to `-0.0126` |"), "-0.0281"),
                ("row-figure", "docs/todo-01-experiments.md", ("recall `0.9375`", "recall `0.9475`"), "0.9475"),
            ):
                with self.subTest(contradiction=label):
                    message = failing_build(label, lambda repo, rel=rel, pair=pair: self._mutate(repo, rel, (pair,)))
                    self.assertIn(rel, message)
                    self.assertIn("wanted figures", message)
                    self.assertIn(found, message)
            # MV-134: a share under its bar, targets that do not add up, a width that is not its table's, other figures in the row.
            corpus = "docs/todo-09-corpus.md"
            for label, rel, pair, found in (
                ("share-answered", self._MV134_REL, ("| 5985 | 0.9914 |", "| 5685 | 0.9417 |"), "0.9417"),
                ("share-twice", self._MV134_REL, ("| 585 | 0.9915 | 580 |", "| 555 | 0.9407 | 580 |"), "0.9407"),
                ("share-same", self._MV134_REL, ("| 348 | 0.9858 | measured |", "| 314 | 0.8895 | measured |"), "0.8895"),
                ("other-role-text", self._MV134_REL, ("before and after, 45 have", "before and after, 54 have"), "54 of 3,736"),
                ("other-role-table", self._MV134_REL, ("| 3736 | 3691 | 45 |", "| 3736 | 3682 | 54 |"), "54 of 3736"),
                ("same-role", self._MV134_REL, ("| 3736 | 3691 | 45 |", "| 3736 | 3619 | 45 |"), "45 of 3736"),
                ("asked", self._MV134_REL, ("1,061 of the 6,037 private", "1,061 of the 6,073 private"), "6,073"),
                ("targets-sum", self._MV134_REL, ("the role target of 1,061 of", "the role target of 1,601 of"), "1,601"),
                ("gained", self._MV134_REL, ("| 0.0120 | 429 | 366 |", "| 0.0120 | 492 | 366 |"), "gained 492"),
                ("lost", self._MV134_REL, ("| private | one label | 3736 | 365 | 1 |", "| private | one label | 3736 | 356 | 1 |"), "lost 366"),
                ("pairs", self._MV134_REL, ("204 are now split", "240 are now split"), "another pair 240"),
                (
                    "not-mostly",  # adds up, but most changes are no longer between one role and none agreed
                    self._MV134_REL,
                    ("204 are now split", "1204 are now split", "the role target of 1,061 of", "the role target of 2,061 of"),
                    "another pair 1204",
                ),
                ("width-gemma", self._MV134_REL, ("Gemma says yes on 36 %", "Gemma says yes on 63 %"), "63 %"),
                ("width-qwen", self._MV134_REL, ("| 1550 | 0.2570 |", "| 1550 | 0.2750 |"), "0.2750"),
                ("width-differ", self._MV134_REL, ("| private | 1418 | 748 | 120 |", "| private | 1418 | 784 | 120 |"), "784 and 120"),
                ("width-split", self._MV134_REL, ("| 5131 | 0.8499 | 868 |", "| 5131 | 0.8499 | 886 |"), "886 split"),
                ("row-other", corpus, ("`45` of `3,736`", "`54` of `3,736`"), "54, 3,736"),
                ("row-target", corpus, ("`1,061` of `6,037`", "`1,601` of `6,037`"), "1,601, 6,037"),
                ("row-width", corpus, ("`36 %`", "`63 %`"), "63, 26"),
                ("row-differ", corpus, ("the `868` where", "the `886` where"), "found 886"),
                # MV-136: a failed condition at its bar, a held one under it, figures that are not their tables', other figures in the row.
                ("kappa-at-bar", self._MV136_REL, ("| 0.4179 | 0.60 |", "| 0.6000 | 0.60 |"), "0.6000 at the bar 0.60"),
                ("beyond-at-bar", self._MV136_REL, ("| 0.2500 (21 of 84) | 0.35 |", "| 0.3500 (21 of 84) | 0.35 |"), "0.3500 at the bar 0.35"),
                ("share-at-bar", self._MV136_REL, ("| 0.0063 (21 of 3360) | 0.01 |", "| 0.0100 (21 of 3360) | 0.01 |"), "0.0100 at the bar 0.01"),
                ("docs-under-bar", self._MV136_REL, ("| Documents they stand in | 10 | 10 |", "| Documents they stand in | 9 | 10 |"), "9 documents at the bar 10"),
                ("docs-read", self._MV136_REL, ("| 10 | 10 | 40 documents |", "| 10 | 10 | 41 documents |"), "41 and 40"),
                ("kappa-table", self._MV136_REL, ("| 3062 | 0.4179 |", "| 3062 | 0.4197 |"), "0.4197"),
                ("beyond-table", self._MV136_REL, ("| all | 3360 | 84 | 21 |", "| all | 3360 | 84 | 12 |"), "12"),
                ("beyond-count", self._MV136_REL, ("(21 of 84)", "(12 of 84)", "| all | 3360 | 84 | 21 |", "| all | 3360 | 84 | 12 |"), "12"),
                ("sample", self._MV136_REL, ("| 3360 sentences of the sample |", "| 3630 sentences of the sample |"), "(3358, 84, 0.4179, 3360"),
                ("yes-share", self._MV136_REL, ("| 3358 | 288 | 0.0858 |", "| 3358 | 288 | 0.0885 |"), "288 of 3358, 0.0885"),
                ("mark-row-kappa", corpus, ("Kappa `0.4179`", "Kappa `0.4197`"), "0.4197, 0.60"),
                ("mark-row-beyond", corpus, ("`21` of `84`", "`12` of `84`"), "12, 84"),
                ("mark-row-share", corpus, ("`0.0063` of all", "`0.0036` of all"), "0.0036, 0.01"),
                # MV-130: a figure at its bar, an invalid reading, another figure in the table of agreement, counts that give another kappa.
                ("grounds-valid", self._MV130_REL, ("| 0.9862 | 1.0000 | 0.9972 | 1.0000 |", "| 0.9262 | 1.0000 | 0.9972 | 1.0000 |"), "0.9262"),
                ("grounds-twice", self._MV130_REL, ("| 4 | The same answer twice | at least 0.90 | 1.0000 |", "| 4 | The same answer twice | at least 0.90 | 0.8900 |"), "0.8900"),
                ("grounds-at-bar", self._MV130_REL, ("| at least 0.60 | 0.2261, **missed**", "| at least 0.20 | 0.2261, **missed**"), "0.2261"),
                ("grounds-low-at-bar", self._MV130_REL, ("| at least 0.50 | 0.0839, **missed**", "| at least 0.08 | 0.0839, **missed**"), "0.0839"),
                ("grounds-kappa-table", self._MV130_REL, ("| 10 | 0.2261 | 0.0839 to", "| 10 | 0.2216 | 0.0839 to"), "0.2216"),
                ("grounds-low-table", self._MV130_REL, ("| 0.3763 | 0.2464 to 0.5053 |", "| 0.3763 | 0.2446 to 0.5053 |"), "0.2446"),
                ("grounds-high-at-bar", self._MV130_REL, ("| 0.2464 to 0.5053 |", "| 0.2464 to 0.6053 |"), "0.6053"),
                ("grounds-counts", self._MV130_REL, ("| 362 | 270 | 38 | 25 | 29 |", "| 362 | 270 | 38 | 29 | 25 |"), "counted 0."),
                ("grounds-both-wrong", self._MV130_REL, ("0.2261, **missed**", "0.2216, **missed**", "| 10 | 0.2261 |", "| 10 | 0.2216 |"), "counted 0.2261"),
                ("grounds-sum", self._MV130_REL, ("| 358 | 301 |", "| 385 | 301 |"), "of the section"),
                ("grounds-claims", self._MV130_REL, ("| section | all | 363 | 40 | 358 |", "| section | all | 366 | 40 | 358 |"), "366 in 40"),
                ("grounds-shown", self._MV130_REL, ("on 363 public claims in 40 documents", "on 336 public claims in 40 documents"), "336 in 40"),
                ("grounds-row-claims", corpus, ("On `363` public claims", "On `336` public claims"), "336, 0.2261"),
                ("grounds-row-kappa", corpus, ("`0.3763` on the paragraph", "`0.3673` on the paragraph"), "0.3673"),
                ("grounds-row-low", corpus, ("lower ends `0.0839`", "lower ends `0.0893`"), "0.0893"),
                # MV-137: an interval that reaches the margin, a difference that is not the figures', another margin, size or population.
                ("short-margin", self._MV137_REL, ("| `-0.0161` to `0.0381` |", "| `-0.0361` to `0.0381` |"), "-0.0361"),
                ("short-difference", self._MV137_REL, ("| `0.0024` | `-0.0028` to", "| `0.0042` | `-0.0028` to"), "0.0042"),
                ("short-baseline", self._MV137_REL, ("| D128 | `0.4830` | `0.4729` | `0.0101` |", "| D128 | `0.4830` | `0.4739` | `0.0101` |"), "0.4739"),
                ("short-other-margin", self._MV137_REL, ("rules out a loss of `0.03` or more", "rules out a loss of `0.04` or more"), "margin"),
                ("short-cut", self._MV137_REL, ("the first `256` and `128` principal components", "the first `256` and `182` principal components"), "182"),
                ("short-row-size", corpus, ("so `128` is the candidate", "so `182` is the candidate"), "182"),
                ("short-row-full", corpus, ("as all `1,024`", "as all `1,042`"), "1,042"),
                ("short-row-figure", corpus, ("macro-F1 `0.0101`", "macro-F1 `0.0110`"), "0.0110"),
                ("short-row-interval", corpus, ("to `0.0078`)", "to `0.0087`)"), "0.0087"),
                ("short-row-sentences", corpus, ("`4,165` private", "`4,156` private"), "4,156"),
                ("short-row-documents", corpus, ("private sentences in `24` documents;", "private sentences in `42` documents;"), "4,165, 42"),
                # OOD-08: a reading, table and counts that differ, an interval without 0, errors that do not add up, other figures in the row.
                ("band-reading", self._OOD08_REL, ("public pairs is `0.9615`", "public pairs is `0.9651`"), "0.9651"),
                ("band-fast", self._OOD08_REL, ("alone reaches `0.9635`", "alone reaches `0.9653`"), "0.9653"),
                ("band-difference", self._OOD08_REL, ("**`-0.0021`** |", "**`-0.0012`** |"), "-0.0012"),
                ("band-counts", self._OOD08_REL, ("(`463` of `480`)", "(`436` of `480`)"), "counted"),
                ("band-no-zero", self._OOD08_REL, ("to `0.0115`. That", "to `-0.0015`. That", "`-0.0146` to `0.0115` |", "`-0.0146` to `-0.0015` |"), "-0.0015"),
                ("band-pairs", self._OOD08_REL, ("on the `720` public pairs is", "on the `270` public pairs is"), "counted"),
                ("band-error-sum", self._OOD08_REL, ("of F's `28` errors", "of F's `82` errors"), "82 errors"),
                ("band-reach", self._OOD08_REL, ("holds only `11` of", "holds only `17` of"), "17 of 28"),
                ("band-row-figure", "docs/todo-01-experiments.md", ("`0.9615` with the model", "`0.9651` with the model"), "0.9651"),
                ("band-row-errors", "docs/todo-01-experiments.md", ("Only `11` of the", "Only `17` of the"), "17, 28"),
                ("band-row-cut", "docs/todo-01-experiments.md", ("is the fast score alone at `5.5625`", "is the fast score alone at `5.5265`"), "5.5265"),
                # MV-138: E outside interval, lower end at/below 0.10, mean of 15 models mismatch, row mismatch.
                ("cutoff-e-low", self._MV138_REL, ("**`0.1192` to `0.1493`**", "**`0.0992` to `0.1493`**"), "0.0992"),
                ("cutoff-model-mean", self._MV138_REL, ("| Fold 0 | `0.6402` |", "| Fold 0 | `0.0702` |"), "mean"),
                ("cutoff-row-e", corpus, ("`E = 0.1339`", "`E = 0.1399`"), "0.1399"),
                # MV-135: step 2 role difference mismatch, step 3 nested error mismatch, row mismatch.
                ("retrain-role-diff", self._MV135_STEP2_REL, ("| (b) public | 2,283 | 40 | 0.7199 | 0.7219 | +0.0020 |", "| (b) public | 2,283 | 40 | 0.7199 | 0.7219 | +0.0200 |"), "+0.0200"),
                ("retrain-head-under-bar", self._MV135_STEP2_REL, ("| (a) private | 5,131 | 24 | 1,418 | 0.8162 | 0.7774 to 0.8411 |", "| (a) private | 5,131 | 24 | 1,418 | 0.5800 | 0.5200 to 0.6400 |"), "0.5800"),
                ("prod-err-pct", self._MV135_REL, ("Nested `error_accepted` is `10.32%` (`0.103215`)", "Nested `error_accepted` is `12.32%` (`0.103215`)"), "12.32"),
                ("prod-row-tau", corpus, ("`role_accept_tau = 0.7302`, nested `error_accepted = 0.1032`", "`role_accept_tau = 0.7502`, nested `error_accepted = 0.1032`"), "0.7502"),
                # MV-141: kappa below clear bar, E above clear bar, mark range mismatch, row mismatch.
                ("mv141-kappa-low", self._MV141_REL, ("| Role Cohen's kappa | `0.7233` | `0.7233325133236445` | `[0.6974, 0.7482]` |", "| Role Cohen's kappa | `0.6233` | `0.7233325133236445` | `[0.5974, 0.6482]` |"), "0.6233"),
                ("mv141-e-high", self._MV141_REL, ("| Calibrated accepted role error (`E`) | `0.0781` | `0.07805724197745013` | `[0.0619, 0.0952]` |", "| Calibrated accepted role error (`E`) | `0.1481` | `0.07805724197745013` | `[0.1219, 0.1652]` |"), "0.1481"),
                ("mv141-marks-range", self._MV141_REL, ("| `0.8077`–`0.9263` |", "| `0.7077`–`0.9263` |"), "0.7077"),
                ("mv141-row-kappa", corpus, ("`role_kappa = 0.7233`", "`role_kappa = 0.7933`"), "0.7933"),
                # MV-131 Part 2b: validity repair/fail, forced-finds fail, judge synthetic contradiction.
                ("mv131-val-fail", self._MV131_REL, ("| `gemma` | `c2.gemma-26b` | `537/549` (`0.9781420765027322`) | `56/56` (`1.0`) | `53/56` (`0.9464285714285714`) | `15/16` (`0.9375`) | `false` | **pass** (`valid: true`) |", "| `gemma` | `c2.gemma-26b` | `537/549` (`0.9781420765027322`) | `56/56` (`1.0`) | `53/56` (`0.9464285714285714`) | `15/16` (`0.9375`) | `true` | **pass** (`valid: true`) |"), "repair"),
                ("mv131-ff-fail", self._MV131_REL, ("| `gemma` | `c2.gemma-26b` | `135/135` | `8` | `0.05925925925925926` | `[0.027777777777777776, 0.09774830432725166]` | **pass** (`passes_safety: true`) |", "| `gemma` | `c2.gemma-26b` | `135/135` | `25` | `0.18518518518518517` | `[0.1200, 0.2600]` | **fail** (`passes_safety: false`) |"), "forced"),
                ("mv131-judge-synth-pass", self._MV131_REL, ("| `claude-sonnet-5-5` | `16/16` (`1.0`) | `13/16` (`0.8125`) | `29/30` (`0.9666666666666667`) | `28/29` (`0.9655172413793104`) | `28/30` (`0.9333333333333333`) | `synthetic_below_0.85` | **fail** (`false`) | `0/207` (`0.0`, not run) |", "| `claude-sonnet-5-5` | `16/16` (`1.0`) | `15/16` (`0.9375`) | `29/30` (`0.9666666666666667`) | `28/29` (`0.9655172413793104`) | `28/30` (`0.9333333333333333`) | `synthetic_below_0.85` | **fail** (`false`) | `0/207` (`0.0`, not run) |"), "0.9375"),
                # MV-142 Step 2: placement CI <= 0.55, transfer r < 0.85, Δ_pos CI > 0, row mismatch.
                ("mv142-home-ci-low", self._MV142_REL, ("| Student soft (primary) | `home_pair_acc` | `0.6273` | `[0.5916, 0.6582]` |", "| Student soft (primary) | `home_pair_acc` | `0.6273` | `[0.5416, 0.6582]` |"), "0.5416"),
                ("mv142-transfer-r-low", self._MV142_REL, ("| Empirical log-lift transition matrix | `0.9407` |", "| Empirical log-lift transition matrix | `0.8407` |"), "0.8407"),
                ("mv142-pos-ci-positive", self._MV142_REL, ("| `Δ_pos` (within-section thirds) | `0.0072` | `[-0.0103, 0.0212]` |", "| `Δ_pos` (within-section thirds) | `0.0072` | `[0.0013, 0.0212]` |"), "0.0013"),
                ("mv142-row-home-mismatch", corpus, ("`home_pair_acc = 0.6273 [0.5916, 0.6582]`", "`home_pair_acc = 0.6999 [0.5916, 0.6582]`"), "0.6999"),
                # MV-143 Step 2: marks CI > 0, hybrid Disc CI > 0, bge CI <= 0.55, row mismatch.
                ("mv143-marks-ci-positive", self._MV143_REL, ("| `roles_plus_marks - roles_only` | `home_pair_acc` | Primary | `+0.0023` | `[-0.0214, +0.0213]` |", "| `roles_plus_marks - roles_only` | `home_pair_acc` | Primary | `+0.0023` | `[+0.0014, +0.0213]` |"), "+0.0014"),
                ("mv143-hybrid-disc-positive", self._MV143_REL, ("| `hybrid_bge_plus_d161 - bge_only` | `home_pair_acc` | Primary | `+0.0055` | `[-0.0008, +0.0125]` |", "| `hybrid_bge_plus_d161 - bge_only` | `home_pair_acc` | Primary | `+0.0055` | `[+0.0008, +0.0125]` |"), "+0.0008"),
                ("mv143-bge-ci-low", self._MV143_REL, ("| `bge_only` | Primary (Arm C) | `home_pair_acc` | Primary | `0.5883` | `[0.5574, 0.6196]` |", "| `bge_only` | Primary (Arm C) | `home_pair_acc` | Primary | `0.5883` | `[0.5474, 0.6196]` |"), "0.5474"),
                ("mv143-row-bge-mismatch", corpus, ("`0.7715 [0.7392, 0.8016]`", "`0.7999 [0.7392, 0.8016]`"), "0.7999"),
                # MV-144 Step 2: centered CI <= 0, pca128 lo >= -0.015, hybrid Disc intr CI <= 0, row mismatch.
                ("mv144-centered-ci-nonpos", self._MV144_REL, ("| `bge_centered - bge_only` | `home_pair_acc` | Primary | `+0.0573` | `[+0.0449, +0.0699]` |", "| `bge_centered - bge_only` | `home_pair_acc` | Primary | `+0.0573` | `[-0.0049, +0.0699]` |"), "-0.0049"),
                ("mv144-pca128-ci-noninf", self._MV144_REL, ("| `bge_centered_pca128 - bge_centered` | `home_pair_acc` | Primary | `-0.0161` | `[-0.0218, -0.0103]` |", "| `bge_centered_pca128 - bge_centered` | `home_pair_acc` | Primary | `-0.0110` | `[-0.0140, -0.0080]` |"), "-0.0140"),
                ("mv144-hybrid-intr-nonpos", self._MV144_REL, ("| `hybrid_centered_plus_d161 - bge_centered` | `intruder_auc` | Primary | `+0.0093` | `[+0.0015, +0.0251]` |", "| `hybrid_centered_plus_d161 - bge_centered` | `intruder_auc` | Primary | `+0.0093` | `[-0.0015, +0.0251]` |"), "-0.0015"),
                ("mv144-row-cb-mismatch", corpus, ("`Δ_home_pair_acc = +0.0573 [+0.0449, +0.0699]`", "`Δ_home_pair_acc = +0.0999 [+0.0449, +0.0699]`"), "+0.0999"),
                # MV-145 Step 2: centered PR CI <= 0, fast OOF PR CI <= 0, funnel CI lo >= 0.70, row mismatch.
                ("mv145-centered-pr-nonpos", self._MV145_REL, ("| `bge_centered_margin - bge_only_margin` | `pr_auc` | Primary | `+0.0821` | `[+0.0593, +0.1151]` |", "| `bge_centered_margin - bge_only_margin` | `pr_auc` | Primary | `+0.0821` | `[-0.0093, +0.1151]` |"), "-0.0093"),
                ("mv145-fast-pr-nonpos", self._MV145_REL, ("| `fast_oof_logistic - bge_centered_margin` | `pr_auc` | Primary | `+0.0513` | `[+0.0005, +0.0931]` |", "| `fast_oof_logistic - bge_centered_margin` | `pr_auc` | Primary | `+0.0513` | `[-0.0005, +0.0931]` |"), "-0.0005"),
                ("mv145-funnel-clears-bar", self._MV145_REL, ("| `fast_oof_logistic` | Primary (Arm D) | `funnel_recall_at_20pct` | Primary | `0.5525` | `[0.4581, 0.6369]` |", "| `fast_oof_logistic` | Primary (Arm D) | `funnel_recall_at_20pct` | Primary | `0.7525` | `[0.7100, 0.7900]` |"), "0.7100"),
                ("mv145-row-cb-mismatch", corpus, ("`Δ_PR_AUC = +0.0821 [+0.0593, +0.1151]`", "`Δ_PR_AUC = +0.0999 [+0.0593, +0.1151]`"), "+0.0999"),
                # MV-146 Step 2: qwen/gemma synthetic accuracy >= 0.85, count mismatch, row mismatch.
                ("mv146-qwen-syn-passes", self._MV146_REL, ("| `qwen` (`c0.qwen3.8-27b-hq`) | `synthetic_accuracy` | `>= 0.85` | `11 / 16` | `0.6875` |", "| `qwen` (`c0.qwen3.8-27b-hq`) | `synthetic_accuracy` | `>= 0.85` | `14 / 16` | `0.8750` |"), "0.8750"),
                ("mv146-gemma-syn-passes", self._MV146_REL, ("| `gemma` (`c2.gemma-26b`) | `synthetic_accuracy` | `>= 0.85` | `13 / 16` | `0.8125` |", "| `gemma` (`c2.gemma-26b`) | `synthetic_accuracy` | `>= 0.85` | `14 / 16` | `0.8750` |"), "0.8750"),
                ("mv146-qwen-counts-sum", self._MV146_REL, ("| `qwen_slow` | Invalid (`synthetic_accuracy = 0.6875`) | `40` | `181` | `181` | `27` | `0` | `0` | `27` |", "| `qwen_slow` | Invalid (`synthetic_accuracy = 0.6875`) | `40` | `181` | `181` | `27` | `0` | `0` | `28` |"), "28"),
                ("mv146-row-mismatch", corpus, ("`R_exact=0.1492 [0.0924, 0.2065]`", "`R_exact=0.1999 [0.0924, 0.2065]`"), "0.1999"),
                # MV-147 Step 2: qwen_top2 counts sum, R_exact clears bar, row mismatch.
                ("mv147-qwen-counts-sum", self._MV147_REL, ("| `qwen_top2` | Valid | `40` | `181` | `181` | `42` | `3` | `7` | `52` |", "| `qwen_top2` | Valid | `40` | `181` | `181` | `42` | `3` | `7` | `53` |"), "53"),
                ("mv147-qwen-rex-clears", self._MV147_REL, ("| `qwen_top2` | `R_exact` | `0.2320` | `[0.1667, 0.2971]` |", "| `qwen_top2` | `R_exact` | `0.5320` | `[0.4667, 0.5971]` |"), "0.5320"),
                ("mv147-row-mismatch", corpus, ("`R_exact=0.2320 [0.1667, 0.2971]`", "`R_exact=0.2999 [0.1667, 0.2971]`"), "0.2999"),
                # MV-148 Step 2: CV Δ_pr_auc CI lo <= 0, top2 CI lo >= 0.70, row mismatch.
                ("mv148-cv-dpr-nonpos", self._MV148_REL, ("| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_pr_auc` | Primary | `+0.0767` | `[+0.0353, +0.1180]` |", "| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_pr_auc` | Primary | `+0.0767` | `[-0.0053, +0.1180]` |"), "-0.0053"),
                ("mv148-top2-clears-bar", self._MV148_REL, ("| `fast_local_coherence_logistic` | `top2_recall_ceiling` | `97 / 181` | `0.5359` | `[0.4521, 0.6209]` |", "| `fast_local_coherence_logistic` | `top2_recall_ceiling` | `97 / 181` | `0.7359` | `[0.7100, 0.7900]` |"), "0.7100"),
                ("mv148-row-mismatch", corpus, ("`Δ_pr_auc = +0.0767 [+0.0353, +0.1180]`", "`Δ_pr_auc = +0.0999 [+0.0353, +0.1180]`"), "+0.0999"),
                # MV-139 / MV-140 closure: differ passes >= 75%, counts sum mismatch.
                ("mv139-differ-passes", self._MV139_REL, ("Gemma **`8 / 17` (`0.4706`)**", "Gemma **`14 / 17` (`0.8235`)**"), "0.8235"),
                ("mv139-counts-sum", self._MV139_REL, ("`11` yes, `17` no, `2` not sure, `0` unanswered (`28` answered with yes or no).", "`12` yes, `17` no, `2` not sure, `0` unanswered (`28` answered with yes or no)."), "12+17"),
                # MV-149 Step 2: qwen counts sum, R_exact clears bar, row mismatch.
                ("mv149-qwen-counts-sum", self._MV149_REL, ("| `qwen_top4_argmax_fixed_ge6` | `6.0` | `50` | `3` | `9` | `62` |", "| `qwen_top4_argmax_fixed_ge6` | `6.0` | `50` | `3` | `9` | `63` |"), "63"),
                ("mv149-qwen-rex-clears", self._MV149_REL, ("| `qwen_top4_argmax_fixed_ge6` | `R_exact` | `0.2762` | `[0.2043, 0.3543]` |", "| `qwen_top4_argmax_fixed_ge6` | `R_exact` | `0.5762` | `[0.5043, 0.6543]` |"), "0.5762"),
                ("mv149-row-mismatch", corpus, ("`R_exact=0.2762 [0.2043, 0.3543]`", "`R_exact=0.2999 [0.2043, 0.3543]`"), "0.2999"),
                # MV-150 Step 2: qwen counts sum, parse rate clears 0.98, row mismatch.
                ("mv150-qwen-counts-sum", self._MV150_REL, ("| `qwen_listwise_top4` | Invalid (`qwen` failed `main_parse_rate >= 0.98`) | `35` | `1` | `5` | `41` |", "| `qwen_listwise_top4` | Invalid (`qwen` failed `main_parse_rate >= 0.98`) | `35` | `1` | `5` | `42` |"), "42"),
                ("mv150-qwen-parse-clears", self._MV150_REL, ("| `qwen` (`c0.qwen3.8-27b-hq`) | `main_parse_rate / 362` | `>= 0.98` (`>= 355/362`) | `347 / 362` | `0.9586` |", "| `qwen` (`c0.qwen3.8-27b-hq`) | `main_parse_rate / 362` | `>= 0.98` (`>= 355/362`) | `356 / 362` | `0.9834` |"), "0.9834"),
                ("mv150-row-mismatch", corpus, ("`R_exact=0.1934 [0.1402, 0.2515]`", "`R_exact=0.1999 [0.1402, 0.2515]`"), "0.1999"),
                # MV-151 Step 2: OOD counts sum, OOF P_op clears 0.70, row mismatch.
                ("mv151-ood-counts-sum", self._MV151_REL, ("| `xenc_all_argmax_tau_oof` | `1.0` (`xenc_all_discovery_oof`) | `false` | `0` | `0` | `0` | `0` |", "| `xenc_all_argmax_tau_oof` | `1.0` (`xenc_all_discovery_oof`) | `false` | `0` | `0` | `0` | `1` |"), "1"),
                ("mv151-oof-pop-clears", self._MV151_REL, ("| `xenc_all_argmax_tau_oof` | `1.0` | `true` | `xenc_all_discovery_oof` | `1` | `1` | `0` | `104` | `0.0096` (`0.009615384615384616`) | `0.5000` (`0.5`) | `0.0714` (`0.07142857142857142`) |", "| `xenc_all_argmax_tau_oof` | `1.0` | `true` | `xenc_all_discovery_oof` | `1` | `1` | `0` | `104` | `0.0096` (`0.009615384615384616`) | `0.7500` (`0.75`) | `0.0714` (`0.07142857142857142`) |"), "0.7500"),
                ("mv151-row-mismatch", corpus, ("`PR-AUC = 0.1765 [0.1350, 0.3408]`", "`PR-AUC = 0.1999 [0.1350, 0.3408]`"), "0.1999"),
                # MV-152 Step 2: OOD counts sum, OOF standalone P_op clears 0.70, row mismatch.
                ("mv152-ood-counts-sum", self._MV152_REL, ("| `comp_xenc_top4_argmax_tau_oof` | `2.96875` | `5` | `7` | `8` | `20` |", "| `comp_xenc_top4_argmax_tau_oof` | `2.96875` | `5` | `7` | `8` | `21` |"), "21"),
                ("mv152-oof-pop-clears", self._MV152_REL, ("| `comp_xenc_top4_argmax_tau_oof` | `2.96875` | `true` | `23` | `14` | `19` | `191` | `0.1204` (`0.12041884816753927`) | `0.4107` (`0.4107142857142857`) | `0.6364` (`0.6363636363636364`) |", "| `comp_xenc_top4_argmax_tau_oof` | `2.96875` | `true` | `23` | `14` | `19` | `191` | `0.1204` (`0.12041884816753927`) | `0.7500` (`0.75`) | `0.6364` (`0.6363636363636364`) |"), "0.7500"),
                ("mv152-row-mismatch", corpus, ("`PR-AUC = 0.3614`, `ROC-AUC = 0.7248`", "`PR-AUC = 0.3999`, `ROC-AUC = 0.7248`"), "0.3999"),
                # MV-153 Step 2: OOD R_op clears 0.25, Task B delta CI crosses 0, row mismatch.
                ("mv153-ood-r-clears", self._MV153_REL, ("| `d161_move_plus_marks` | `0.959035` (`primary_clears_p70_ff1`) | `0.8966 [0.8296, 0.9526]` | `0.1393 [0.1150, 0.1650]` |", "| `d161_move_plus_marks` | `0.959035` (`primary_clears_p70_ff1`) | `0.8966 [0.8296, 0.9526]` | `0.2600 [0.1150, 0.1650]` |"), "0.2600"),
                ("mv153-taskb-ci-zero", self._MV153_REL, ("| `d161_move_plus_marks - bge_topic` | `+0.1240 [+0.0806, +0.1682]` |", "| `d161_move_plus_marks - bge_topic` | `+0.1240 [-0.0010, +0.1682]` |"), "-0.0010"),
                ("mv153-row-mismatch", corpus, ("`d161_move_plus_marks` `P_op = 0.8966`, `R_op = 0.1393`, `FF_clean/doc = 0.4500`", "`d161_move_plus_marks` `P_op = 0.8966`, `R_op = 0.1999`, `FF_clean/doc = 0.4500`"), "0.1999"),
                # MV-154 Step 2: kappa(V2) clears 0.60, ratio clears 2.0, delta CI crosses 0, row mismatch.
                ("mv154-kappa-clears", self._MV154_REL, ("| `0.5280` (`6187/11717`, `0.5280361867372194`) |", "| `0.6280` (`6187/11717`, `0.6280361867372194`) |"), "0.6280"),
                ("mv154-ratio-clears", self._MV154_REL, ("| `2.3654` (`123/52`, `2.3653846153846154`) |", "| `1.8500` (`123/52`, `1.85`) |"), "1.8500"),
                ("mv154-delta-ci-zero", self._MV154_REL, ("| `[+0.0713, +0.2216]` |", "| `[-0.0010, +0.2216]` |"), "-0.0010"),
                ("mv154-row-mismatch", corpus, ("**`kappa(V2) = 0.5280 [0.4362, 0.6081]`**", "**`kappa(V2) = 0.5111 [0.4362, 0.6081]`**"), "0.5111"),
                # MV-123 Step 2: role kappa below bar, error above 0.30, read_minus_unread CI > 0, row mismatch.
                ("mv123-role-ci-low", self._MV123_REL, ("| `primary` | 29 | 2074 | 0.9735 | 0.6082 [0.5615, 0.6534] | 0.0359 | 1348 | 0.7460 [0.7008, 0.7888] | 0.2107 [0.1740, 0.2498] | yes |", "| `primary` | 29 | 2074 | 0.9735 | 0.6082 [0.5615, 0.6534] | 0.0359 | 1348 | 0.7460 [0.5500, 0.7888] | 0.2107 [0.1740, 0.2498] | yes |"), "0.5500"),
                ("mv123-error-high", self._MV123_REL, ("| `primary` | 29 | 2074 | 0.9735 | 0.6082 [0.5615, 0.6534] | 0.0359 | 1348 | 0.7460 [0.7008, 0.7888] | 0.2107 [0.1740, 0.2498] | yes |", "| `primary` | 29 | 2074 | 0.9735 | 0.6082 [0.5615, 0.6534] | 0.0359 | 1348 | 0.7460 [0.7008, 0.7888] | 0.3500 [0.1740, 0.2498] | yes |"), "0.3500"),
                ("mv123-rmu-ci-pos", self._MV123_REL, ("`0.7908` vs `0.7218`, difference `-0.0690`, 95 % CI `[-0.1321, +0.0000]`", "`0.7908` vs `0.7218`, difference `+0.0690`, 95 % CI `[+0.0100, +0.1200]`"), "+0.0100"),
                ("mv123-row-mismatch", corpus, ("`role_kappa = 0.7460 [0.7008, 0.7888]`", "`role_kappa = 0.7111 [0.7008, 0.7888]`"), "0.7111"),
                ("mark-row-yes", corpus, ("`2.7 %`", "`7.2 %`"), "8.6, 7.2"),
            ):
                with self.subTest(contradiction=label):
                    pairs = tuple(zip(pair[::2], pair[1::2]))
                    message = failing_build(label, lambda repo, rel=rel, pairs=pairs: self._mutate(repo, rel, pairs))
                    self.assertIn(rel, message)
                    self.assertIn("wanted figures", message)
                    self.assertIn(found, message)
            # An audit that stands in the text of another row is not this row's, and a lost row has none.
            for label, pairs in (
                ("audit-next-row", ((_FIXTURE_OOD07_AUDIT, ""), ("- [x] **OOD-08** `[A]` Row.\n", "- [x] **OOD-08** `[A]` Row.\n" + _FIXTURE_OOD07_AUDIT))),
                ("no-row", (("- [x] **OOD-07**", "- **OOD-07**"),)),
            ):
                with self.subTest(audit=label):
                    message = failing_build(label + "-ood07", lambda repo, pairs=pairs: self._mutate(repo, "docs/todo-01-experiments.md", pairs))
                    self.assertIn("docs/todo", message)
                    self.assertIn("audit", message)

            # 5) A record that lost every table line: the build stops; it never shows a placeholder.
            for rel in (
                self._MV117_REL,
                self._MV118_REL,
                self._MV119_REL,
                self._MV121_REL,
                self._MV120_REL,
                self._MV122_REL,
                self._OOD04_REL,
                self._MV125_REL,
                self._OOD06_REL,
                self._MV126_REL,
                self._MV128_REL,
                self._MV127_REL,
                self._MV132_REL,
                self._MV133_REL,
                self._BM02_REL,
                self._BM06_REL,
                self._BM07_REL,
                self._BM08_REL,
                self._BM09_REL,
                self._OOD07_REL,
                self._MV134_REL,
                self._MV136_REL,
                self._MV130_REL,
                self._MV137_REL,
                self._OOD08_REL,
                self._MV138_REL,
                self._MV135_REL,
                self._MV135_STEP2_REL,
                self._MV141_REL,
                self._MV131_REL,
            ):
                with self.subTest(gutted=rel):

                    def gut(repo: pathlib.Path, rel: str = rel) -> None:
                        path = repo / rel
                        text = path.read_text(encoding="utf-8")
                        path.write_text("\n".join(ln for ln in text.splitlines() if not ln.startswith("|")), encoding="utf-8")

                    self.assertIn(rel, failing_build(f"gutted-{pathlib.PurePosixPath(rel).stem[:24]}", gut))

            # 6) A page that passes a length cap even with the in-progress line at its shortest
            #    is not written: the build stops and says which cap and by how much.
            with mock.patch.dict(build_dev_log.PAGE_CAPS, {"prose": 300}):
                message = failing_build("over-cap", lambda repo: None)
            self.assertRegex(message, r"passes its length cap \(prose \d+ > 300\)")

        # The parser of one record fails the same way when called alone, and the lenient listing
        # (`strict=False`, unit level only) leaves an absent record out instead of inventing it.
        with tempfile.TemporaryDirectory() as tmp:
            empty = pathlib.Path(tmp)
            self.assertEqual(build_dev_log.parse_audited_readings(empty), [])
            with self.assertRaises(SystemExit):
                build_dev_log.parse_audited_readings(empty, strict=True)
            readings = build_dev_log.parse_audited_readings(DOCS, strict=True)
            newest_items = ("MV-119", "MV-121", "MV-120", "MV-122", "OOD-04", "OOD-05", "MV-125", "OOD-06", "MV-126", "MV-128", "MV-127", "MV-132", "MV-133", "BM-02", "BM-06", "BM-07", "BM-08", "BM-09", "OOD-07", "MV-134", "MV-136", "MV-130", "MV-137", "OOD-08", "MV-138", "MV-135", "MV-141", "MV-131", "MV-142", "MV-143", "MV-144", "MV-145", "MV-146", "MV-147", "MV-148", "MV-139", "MV-149", "MV-150", "MV-151", "MV-152", "MV-153", "MV-154", "MV-123", "D-191", "D-193", "D-194", "D-198", "D-199", "D-203", "D-208", "D-210", "LY-08", "IR-04", "VF-09")
            without_newest = [r for r in readings if r["item"] not in newest_items]
            page = build_dev_log.render_html(
                build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md"),
                build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100),
                without_newest,
            )
            # Unit level: a reading that was not given is not shown, in no form.
            for item in newest_items:
                self.assertNotIn(item, page)
            self.assertNotIn("n/a", page)
            self.assertIn("<h1>Audited through MV-118; 0 rows in progress</h1>", page)
            # The pointer to the records follows the readings too: the OOD rows by number, the
            # MV rows as a range to the newest one that was given.
            self.assertIn("(OOD-01/02 &amp; MV-42–MV-118 audited; 0 rows in progress,", page)
            self.assertIn(
                "(BM-02/06/07/08/09 &amp; OOD-01/02/04/05/06/07/08 &amp; MV-42–MV-123/125/126/127/128/130/131/132/133/134/135/136/137/138/139/141/142/143/144/145/146/147/148/149/150/151/152/153/154 audited; 0 rows in progress,",
                build_dev_log.render_html(
                    build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md"),
                    build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100),
                    readings,
                ),
            )

    def test_build_line_build_json_and_meta_state_when_built_and_what_is_covered(self) -> None:
        from scripts import build_dev_log

        stamp = self._STAMP
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)

            # 1) The pinned docs state: the newest audited result on the page is the last row of the catalog.
            out_fix = tmp_path / "fixture"
            res, fix_html = self._build(DOCS, out_fix)
            self.assertEqual(res["built_utc"], stamp)
            self.assertEqual(res["covers_through"], FIXTURE_COVERS)
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {stamp} covers-through {FIXTURE_COVERS}")
            build_json = out_fix / "build.json"
            self.assertEqual(
                json.loads(build_json.read_text(encoding="utf-8")),
                {"built_utc": stamp, "covers_through": FIXTURE_COVERS},
            )
            build_dev_log.check_privacy(build_json.read_text(encoding="utf-8"))
            # The page states both: the time in the meta row, the row once, in the title above it.
            self.assertIn(f"<div><dt>Built</dt><dd>{stamp}</dd></div>", fix_html)
            self.assertNotIn("<dt>Covers</dt>", fix_html)
            self.assertIn('<p class="sub">Dev log · Phase 0 · 2026-12-18</p>', fix_html)
            self.assertIn(f"<h1>Audited through {FIXTURE_COVERS}; {FIXTURE_IN_PROGRESS} rows in progress</h1>", fix_html)
            self.assertIn(FIXTURE_POINTER, fix_html)
            self.assertNotIn("<dt>Date</dt>", fix_html)
            # The stamp sits in the title block's meta row, inside the main view, and is no vanity figure.
            meta_m = re.search(r'<header class="titleblock">.*?<dl>(.*?)</dl>', fix_html, flags=re.DOTALL)
            assert meta_m is not None
            self.assertIn(stamp, meta_m.group(1))
            self.assertIsNone(re.search(r"\b[0-9a-f]{7,}\b", meta_m.group(1)))

            # 2) Another build time changes the stamp and nothing else.
            other = "2026-12-19T06:30:15Z"
            _res_other, other_html = self._build(DOCS, tmp_path / "other", built_at=other)
            self.assertNotEqual(other_html, fix_html)
            self.assertEqual(other_html.replace(other, stamp).replace("2026-12-19", "2026-12-18"), fix_html)

            # 3) Without a given time the build stamps the present UTC time.
            before = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
            res_now, now_html = self._build(DOCS, tmp_path / "now", built_at=None)
            after = datetime.datetime.now(datetime.timezone.utc)
            self.assertRegex(res_now["built_utc"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
            built_now = datetime.datetime.strptime(res_now["built_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=datetime.timezone.utc
            )
            self.assertLessEqual(before, built_now)
            self.assertLessEqual(built_now, after)
            self.assertIn(res_now["built_utc"], now_html)

            # 4) A build time that is not UTC in the one format is refused before anything is written.
            for bad in ("2026-12-18 23:00", "2026-12-18T23:00:00+02:00", "now"):
                with self.subTest(bad=bad):
                    with self.assertRaises(SystemExit):
                        build_dev_log.build_dev_log(
                            repo_root=DOCS, out_dir=tmp_path / "bad", template_dir=tpl_dir, built_at=bad
                        )
            self.assertFalse((tmp_path / "bad").exists())

        # covers_through reads only MV-/OOD- result rows, in catalog order; none gives an empty answer.
        self.assertEqual(build_dev_log.covers_through([]), "")
        self.assertEqual(
            build_dev_log.covers_through([{"item": "G-01"}, {"item": "MV-116"}, {"item": "OOD-02"}, {"item": "IR-03"}]),
            "OOD-02",
        )
        self.assertEqual(
            build_dev_log.covers_through([{"item": "MV-141"}, {"item": "MV-131", "covers": "MV-131 Part 2b"}, {"item": "IR-03"}]),
            "MV-131 Part 2b",
        )
        self.assertEqual(
            build_dev_log.covers_through([{"item": "MV-123"}, {"item": "D-191"}, {"item": "IR-03"}]),
            "D-191",
        )
        self.assertEqual(
            build_dev_log.covers_through([{"item": "D-191"}, {"item": "D-193"}, {"item": "IR-03"}]),
            "D-193",
        )
        self.assertEqual(
            build_dev_log.covers_through([{"item": "D-193"}, {"item": "D-194", "covers": "G-04 passed"}, {"item": "IR-03"}]),
            "G-04 passed",
        )

    def test_in_progress_rows_follow_checkboxes_and_tracked_records(self) -> None:
        from scripts import build_dev_log

        # 1) What is parsed from the pinned docs state: the checkbox of each row, the kind of its record.
        states = build_dev_log.parse_row_states(DOCS)
        self.assertEqual(
            states,
            {
                "BM-02": True,
                "BM-05": False,
                "BM-06": True,
                "BM-07": True,
                "BM-08": True,
                "BM-09": True,
                "BM-10": False,
                "MV-37": False,
                "MV-118": True,
                "MV-119": True,
                "MV-120": True,
                "MV-121": True,
                "MV-122": True,
                "MV-123": True,
                "MV-124": False,
                "MV-125": True,
                "MV-126": True,
                "MV-127": True,
                "MV-128": True,
                "MV-129": False,
                "MV-132": True,
                "MV-133": True,
                "MV-134": True,
                "MV-135": True,
                "MV-136": True,
                "MV-130": True,
                "MV-137": True,
                "MV-138": True,
                "MV-141": True,
                "MV-131": True,
                "MV-142": True,
                "MV-143": True,
                "MV-144": True,
                "MV-145": True,
                "MV-146": True,
                "MV-147": True,
                "MV-148": True,
                "MV-139": True,
                "MV-140": True,
                "MV-149": True,
                "MV-150": True,
                "MV-151": True,
                "MV-152": True,
                "MV-153": True,
                "MV-154": True,
                "OOD-02": True,
                "OOD-04": True,
                "OOD-05": True,
                "OOD-06": True,
                "OOD-07": True,
                "OOD-08": True,
                "OOD-11": False,
                "OOD-09": False,
            },
        )
        index = build_dev_log.parse_record_index(DOCS)
        for item, kind in (
            ("MV-37", "freeze"),
            ("MV-84", "results"),
            ("MV-119", "results"),
            ("MV-120", "results"),  # the row has a freeze record too; the results record counts
            ("MV-121", "results"),
            ("MV-122", "results"),
            ("MV-123", "results"),
            ("OOD-04", "results"),  # freeze and results record: the results record counts
            ("OOD-07", "results"),
            ("MV-134", "results"),
            ("MV-135", "results"),
            ("MV-136", "results"),
            ("OOD-08", "results"),
            ("MV-130", "results"),
            ("MV-137", "results"),
            ("MV-138", "results"),
            ("MV-141", "results"),
            ("MV-131", "results"),
            ("MV-142", "results"),
            ("MV-143", "results"),
            ("MV-144", "results"),
            ("MV-145", "results"),
            ("MV-146", "results"),
            ("MV-147", "results"),
            ("MV-148", "results"),
            ("MV-139", "results"),
            ("MV-149", "results"),
            ("MV-150", "results"),
            ("MV-151", "results"),
            ("MV-152", "results"),
            ("MV-153", "results"),
            ("MV-154", "results"),
            ("OOD-11", "freeze"),
            ("MV-127", "results"),  # two results records
            ("BM-02", "results"),
            ("BM-06", "results"),
            ("BM-07", "results"),
            ("BM-08", "results"),
            ("BM-09", "results"),
        ):
            self.assertEqual(index.get(item), kind, f"{item} should read {kind!r}")
        for item in ("MV-124", "MV-129", "OOD-09", "BM-05", "BM-10"):
            self.assertNotIn(item, index, f"{item} has no record in the pinned docs state")

        todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
        readings = build_dev_log.parse_audited_readings(DOCS, strict=True)
        covered = {r["item"] for r in readings}

        def render(row_states: dict[str, bool] | None, record_index: dict[str, str] | None) -> str:
            return build_dev_log.render_html(
                todo_data, decisions, readings, record_index=record_index, row_states=row_states
            )

        def next_line(row_states: dict[str, bool] | None, record_index: dict[str, str] | None) -> str:
            return self._paragraph(render(row_states, record_index), "Next")

        gates = " 0/12 gates read passed."

        # 2) The line of the pinned state. MV-37 (old open row with a
        #    freeze), BM-05 (old open row) and MV-123 (held) are not named.
        page = render(states, index)
        self.assertEqual(self._paragraph(page, "Next"), FIXTURE_NEXT)
        self.assertIn(f"<h1>Audited through {FIXTURE_COVERS}; {FIXTURE_IN_PROGRESS} rows in progress</h1>", page)
        self.assertIn(FIXTURE_POINTER, page)
        # Named without figures: the only digits are row ids, step numbers and the gate count.
        stripped = re.sub(r"(?:BM|MV|OOD)-\d+|Step [12]|\d+/\d+ gates", "", FIXTURE_NEXT)
        self.assertIsNone(re.search(r"\d", stripped), f"Unexpected figure in the in-progress line: {stripped!r}")
        # No note about a row is typed into the builder any more: a row is named, nothing else.
        self.assertFalse(hasattr(build_dev_log, "_NO_RECORD_NOTES"))

        # 3) Each state change on `main` moves a row by parsing alone.
        # A results record lands for a frozen row: it is no longer in progress, and the page says
        # that a result is merged which it does not show yet.
        moved = next_line({**states, "OOD-11": True}, {**index, "OOD-11": "results"})
        self.assertEqual(
            moved, gates + " No record yet: BM-10, MV-124, MV-129, OOD-09. Merged, not yet on this page: OOD-11."
        )
        # The record alone is enough (the row is not ticked yet): never in progress with a results record.
        self.assertEqual(next_line(states, {**index, "OOD-11": "results"}), moved)
        # A row is ticked without a results record (closed otherwise): it leaves the line and nothing is claimed.
        self.assertEqual(next_line({**states, "OOD-11": True}, index), gates + " No record yet: BM-10, MV-124, MV-129, OOD-09.")
        # A freeze lands for a row without a record: it joins the frozen rows.
        self.assertEqual(
            next_line(states, {**index, "OOD-09": "freeze"}),
            gates + " Frozen, Step 2 not yet recorded: OOD-09, OOD-11. No record yet: BM-10, MV-124, MV-129.",
        )
        # New rows appear on `main` that the builder has never heard of: they are named like the others.
        self.assertEqual(
            next_line({**states, "MV-155": False, "OOD-10": False}, {**index, "OOD-10": "freeze"}),
            gates + " Frozen, Step 2 not yet recorded: OOD-10, OOD-11. No record yet: BM-10, MV-124, MV-129, MV-155; +1 more.",
        )
        # Future row hygiene: open, frozen (Step 1), results record (merged, uncovered), and ticked row.
        self.assertEqual(
            next_line({**states, "MV-155": False}, {**index, "MV-155": "freeze"}),
            gates + " Frozen, Step 2 not yet recorded: MV-155, OOD-11. No record yet: BM-10, MV-124, MV-129, OOD-09.",
        )
        self.assertEqual(
            next_line({**states, "MV-155": True}, {**index, "MV-155": "results"}),
            gates + " Frozen, Step 2 not yet recorded: OOD-11. No record yet: BM-10, MV-124, MV-129, OOD-09. Merged, not yet on this page: MV-155.",
        )
        self.assertEqual(
            next_line({**states, "MV-155": True}, index),
            FIXTURE_NEXT,
        )
        # The newest results, which the page now shows, are in no group: not in progress, not
        # "merged, not yet on this page".
        for item in ("MV-123", "MV-126", "MV-127", "MV-128", "MV-132", "MV-133", "BM-02", "BM-06", "BM-07", "BM-08", "BM-09", "OOD-07", "MV-134", "MV-135", "MV-136", "MV-130", "MV-131", "MV-137", "MV-138", "MV-139", "MV-141", "MV-142", "MV-143", "MV-144", "MV-145", "MV-146", "MV-147", "MV-148", "MV-149", "MV-150", "MV-151", "MV-152", "MV-153", "MV-154", "OOD-08"):
            self.assertNotIn(item, self._paragraph(page, "Next"))
        # Everything landed and is covered, or nothing is known: the line names no row at all.
        for row_states, record_index in (({}, {}), (None, None), ({k: True for k in states}, index)):
            done_page = render(row_states, record_index)
            self.assertEqual(self._paragraph(done_page, "Next"), " 0/12 gates read passed.")
            self.assertIn("; 0 rows in progress</h1>", done_page)

        # 4) Finding 1 of the review of PR #1647. An open row reads "Frozen, Step 2 not yet recorded" only
        #    when its record is a Step 1 freeze. MV-124's record, in the form PR #1644 merges it, is
        #    the record of a page: the row is named as that, and never as a queued Step 2.
        kind = build_dev_log._record_kind
        for name, heading, expected in (
            ("d119-mv122-production-checkpoint-r313.md", " · D-119 production checkpoint and calibrated serve bundle: Step 1 freeze", "freeze"),
            ("d118-ood04-redundancy-generalization-r313.md", " · D-118 Cross-Domain Generalization: Step 1 D-034 Freeze", "freeze"),
            ("d119-ood07-public-topup-r313.md", " Step 1: D-119 blind freeze of the public top-up set (R313/A562)", "freeze"),
            (_MV124_RECORD_NAME, _MV124_RECORD.splitlines()[0][len("# MV-124") :], "page"),
            ("fixture-preview-r313.md", " · A private preview for the reader", "page"),
            ("fixture-run-results-r313.md", " · Fixture run", "results"),
            ("fixture-run-r313.md", " step 2 execution results", "results"),
            ("fixture-run-results-r313.md", " · Fixture run: Step 1 freeze", "results"),  # the file name decides first
            # Finding 3 of the review of PR #1650: the word "results" in the heading of a Step 1
            # freeze does not make it a results record ...
            ("fixture-reader-r313.md", " · Step 1 freeze of the results reader", "freeze"),
            ("fixture-run-r313.md", " · Fixture run: Step 1 D-034 Freeze (results follow in Step 2)", "freeze"),
            ("fixture-schema-r313.md", " · Results schema: Step 1 freeze", "freeze"),
            # ... but a record of both steps, which names the Step 2 results, still is one.
            ("fixture-both-r313.md", " (v4) · Fixture scheme: Step 1 Freeze & Step 2 Dual-3090 Results", "results"),
            ("fixture-both-r313.md", " · Step 1 freeze and Step 2 results", "results"),
            ("fixture-both-r313.md", " · Step 1 Freeze + Step 2 Results (lane A1)", "results"),
            # Finding 2 of the review of PR #1656: a freeze heading that names the Step 2 results is
            # a freeze too. Only a heading that ends on the pair is the record of both steps.
            ("fixture-run-r313.md", " · Step 1 freeze before the Step 2 results", "freeze"),
            ("fixture-run-r313.md", " · Step 1 freeze, Step 2 results follow", "freeze"),
            ("fixture-run-r313.md", " · Step 1 freeze and Step 2 results reader", "freeze"),
            ("fixture-run-r313.md", " · Reader of the Step 2 results: Step 1 D-034 Freeze", "freeze"),
            ("fixture-run-r313.md", " · Step 2 results", "results"),
            # Finding 3 of the review of PR #1664: a freeze before the results that names no step, and
            # a pair whose second half says that there are no results.
            ("fixture-run-r313.md", " · Freeze before the Step 2 results", "freeze"),
            ("fixture-run-r313.md", " · Step 1 freeze and Step 2 protocol, no results", "freeze"),
            ("fixture-run-r313.md", " · Step 1 freeze and Step 2 protocol without results", "freeze"),
            # The review of PR #1708: a Step 1 that says "frozen before" and not "freeze" (MV-134 to MV-136).
            ("mv134-relabel-r313.md", " Step 1: the relabelling of roles and of `states_own_conclusion`, frozen before any reading", "freeze"),
            ("mv135-retrain-r313.md", " step 1: the retraining on MV-134's labels, frozen before those labels exist", "freeze"),
            # The review of PR #1717: MV-138's Step 1 says only that it was "frozen blind", as its last words. The rule
            # is no looser for a heading that says something else of the blind freeze, or that names a Step 2.
            ("mv138-role-cutoff-public-r313.md", " step 1: does the role cut-off fitted on private reports hold on public text, frozen blind", "freeze"),
            ("mv141-prod-ood-check-r313.md", " · Public OOD-01 collapse check of the MV-135 production serve bundle: Step 1 D-034 Freeze", "freeze"),
            ("mv141-prod-ood-check-results-r313.md", " · Public OOD-01 collapse check: Step 2 results", "results"),
            ("fixture-run-results-r313.md", " step 1: the run, frozen blind", "results"),  # the file name decides first
            ("fixture-run-r313.md", " step 1: the run, not frozen blind", "other"),
            ("fixture-run-r313.md", " step 1: the run, to be frozen blind", "other"),
            ("fixture-run-r313.md", " step 1: why the run, frozen blind, was stopped", "other"),
            ("fixture-run-r313.md", " step 2 of the run, frozen blind", "other"),
            ("fixture-run-r313.md", " step 1 and step 2 of the run, frozen blind", "other"),
            ("fixture-run-r313.md", " step 2 after step 1, frozen blind", "other"),
            ("fixture-notes-r313.md", " · Notes on a pilot, frozen blind", "other"),
            ("fixture-trial-r313.md", " Step 1b: a second trial, frozen before any request of it", "freeze"),
            ("fixture-run-r313.md", " Step 1: the run, frozen before the Step 2 results", "freeze"),
            ("fixture-run-results-r313.md", " Step 1: the run, frozen before any reading", "results"),  # the file name decides first
            ("fixture-run-r313.md", " Step 2 results on the set of Step 1, frozen before any reading", "results"),
            ("fixture-run-r313.md", " Step 1: the design, not frozen before the review", "other"),
            ("fixture-run-r313.md", " Step 1: the design, to be frozen", "other"),
            ("fixture-notes-r313.md", " · Notes on a pilot", "other"),
            ("fixture-freeze-r313.md", " · A freeze of something, no step named", "other"),
        ):
            self.assertEqual(kind(name, heading), expected, f"{name}: {heading!r}")
        with tempfile.TemporaryDirectory() as tmp:
            repo = _copy_fixture(pathlib.Path(tmp) / "repo")
            discovery = repo / "docs" / "discovery"
            (discovery / _MV124_RECORD_NAME).write_text(_MV124_RECORD, encoding="utf-8")
            page_index = build_dev_log.parse_record_index(repo)
            self.assertEqual(page_index["MV-124"], "page")
            self.assertEqual(
                build_dev_log.in_progress_rows(build_dev_log.parse_row_states(repo), page_index, covered),
                {"frozen": ["OOD-11"], "page": ["MV-124"], "other": [], "open": ["BM-10", "MV-129", "OOD-09"], "uncovered": []},
            )
            _res, page_html = self._build(repo, pathlib.Path(tmp) / "out")
            self.assertEqual(
                self._paragraph(page_html, "Next"),
                gates + " Frozen, Step 2 not yet recorded: OOD-11. Page record, no Step 2 run: MV-124. No record yet: BM-10, MV-129, OOD-09.",
            )
            queued_m = re.search(r" Frozen, Step 2 not yet recorded: ([^.]*)\.", self._paragraph(page_html, "Next"))
            assert queued_m is not None
            self.assertNotIn("MV-124", queued_m.group(1))
            # The row is still open: it stays in the count of rows in progress.
            self.assertIn(f"; {FIXTURE_IN_PROGRESS} rows in progress</h1>", page_html)

            # A record that is neither a freeze, a page nor a result is called no more than that.
            (discovery / "fixture-mv129-pilot-r313.md").write_text("# MV-129 · Notes on a pilot\n", encoding="utf-8")
            with self._room_for_names():
                _res, other_html = self._build(repo, pathlib.Path(tmp) / "out-other")
            self.assertEqual(
                self._paragraph(other_html, "Next"),
                gates
                + " Frozen, Step 2 not yet recorded: OOD-11. Page record, no Step 2 run: MV-124."
                " Record of another kind: MV-129. No record yet: BM-10, OOD-09.",
            )
            # When a row has several records the furthest one counts, whatever the file order.
            (discovery / "a-fixture-mv129-freeze-r313.md").write_text("# MV-129 · Fixture run: Step 1 freeze\n", encoding="utf-8")
            (discovery / "z-fixture-mv124-freeze-r313.md").write_text("# MV-124 · Fixture run: Step 1 D-034 Freeze\n", encoding="utf-8")
            both = build_dev_log.parse_record_index(repo)
            self.assertEqual((both["MV-124"], both["MV-129"]), ("freeze", "freeze"))

            # 5) Finding 5: a row marked `[~]` (partly done) is not ticked and stays in the line.
            partly = _copy_fixture(pathlib.Path(tmp) / "partly")
            self._mutate(
                partly,
                "docs/todo-09-corpus.md",
                (("- [ ] **MV-129** `[A]` Row.\n", "- [~] **MV-129** `[A]` Row.\n"), ("- [x] **MV-121**", "- [X] **MV-121**")),
            )
            self._mutate(partly, "docs/todo-01-experiments.md", (("- [ ] **OOD-11**", "- [~] **OOD-11**"),))
            partly_states = build_dev_log.parse_row_states(partly)
            self.assertEqual(partly_states, states)
            _res, partly_html = self._build(partly, pathlib.Path(tmp) / "out-partly")
            self.assertEqual(self._paragraph(partly_html, "Next"), FIXTURE_NEXT)
            self.assertIn(f"; {FIXTURE_IN_PROGRESS} rows in progress</h1>", partly_html)

            # 6) The record index reads headings only; a result without a parser never reaches the page.
            moved_repo = _copy_fixture(pathlib.Path(tmp) / "moved")
            moved_discovery = moved_repo / "docs" / "discovery"
            (moved_discovery / "fixture-ood11-results-r313.md").write_text(
                "# OOD-11 · Fixture run: Step 2 Results\n\n`roc_auc = 0.4242`\n", encoding="utf-8"
            )
            # An older lowercase heading is still a results record; a file without a row heading is skipped.
            (moved_discovery / "fixture-ood09-r313.md").write_text("# OOD-09 step 2 execution results\n\n`roc_auc = 0.5151`\n", encoding="utf-8")
            (moved_discovery / "notes.md").write_text("# Notes on MV-124\n", encoding="utf-8")
            moved_index = build_dev_log.parse_record_index(moved_repo)
            self.assertEqual(moved_index["OOD-11"], "results")
            self.assertEqual(moved_index["OOD-09"], "results")
            self.assertNotIn("MV-124", moved_index)
            _res, moved_html = self._build(moved_repo, pathlib.Path(tmp) / "out-moved")
            self.assertEqual(
                self._paragraph(moved_html, "Next"),
                gates + " No record yet: BM-10, MV-124, MV-129. Merged, not yet on this page: OOD-09, OOD-11.",
            )
            for unaudited in ("0.4242", "0.5151"):
                self.assertNotIn(unaudited, moved_html, "A result without a parser must not reach the page")

            # Finding 3 on a page: a row whose only record is a Step 1 freeze with the word
            # "results" in its heading is frozen. It is not read as a merged result.
            frozen_repo = _copy_fixture(pathlib.Path(tmp) / "frozen")
            (frozen_repo / "docs" / "discovery" / "fixture-mv129-reader-r313.md").write_text(
                "# MV-129 · Fixture run: Step 1 freeze of the results reader\n\nNo figure here.\n", encoding="utf-8"
            )
            self.assertEqual(build_dev_log.parse_record_index(frozen_repo)["MV-129"], "freeze")
            _res, frozen_html = self._build(frozen_repo, pathlib.Path(tmp) / "out-frozen")
            self.assertEqual(
                self._paragraph(frozen_html, "Next"),
                gates + " Frozen, Step 2 not yet recorded: MV-129, OOD-11. No record yet: BM-10, MV-124, OOD-09.",
            )
            self.assertNotIn(build_dev_log._MERGED_LABEL, frozen_html)

        # 7) The parsed groups, at unit level. A covered result is not "merged, not yet on this page".
        self.assertEqual(
            build_dev_log.in_progress_rows(states, index, covered),
            {"frozen": ["OOD-11"], "page": [], "other": [], "open": ["BM-10", "MV-124", "MV-129", "OOD-09"], "uncovered": []},
        )
        self.assertEqual(build_dev_log.in_progress_rows(states, index, covered - {"MV-121"})["uncovered"], ["MV-121"])
        self.assertEqual(
            build_dev_log.in_progress_rows(states, index, covered - {"OOD-05", "MV-125", "OOD-06"})["uncovered"],
            ["MV-125", "OOD-05", "OOD-06"],
        )
        # A held row and a row below the watched range are in no group, whatever their record.
        from unittest import mock

        self.assertEqual(build_dev_log._HELD_ROWS, frozenset())
        for record_kind in ("freeze", "page", "other", ""):
            with mock.patch.object(build_dev_log, "_HELD_ROWS", frozenset({"MV-129"})):
                groups = build_dev_log.in_progress_rows(states, {**index, "MV-129": record_kind, "MV-37": record_kind}, covered)
            self.assertNotIn("MV-129", sum(groups.values(), []))
            self.assertNotIn("MV-37", sum(groups.values(), []))
        # The BM rows are looked at from BM-06 on (the review of PR #1693): an open one is named like
        # the others, and it moves by parsing alone when it is frozen, gets its results or is ticked.
        groups = build_dev_log.in_progress_rows({**states, "BM-01": False, "BM-05": False}, {**index, "BM-05": "freeze"}, covered)
        self.assertEqual([item for item in sum(groups.values(), []) if item.startswith("BM-")], ["BM-10"])
        for record_kind, ticked, group in (("freeze", False, "frozen"), ("results", False, "uncovered"), ("results", True, "uncovered"), ("", True, "")):
            groups = build_dev_log.in_progress_rows({**states, "BM-10": ticked}, {**index, "BM-10": record_kind}, covered)
            self.assertEqual([name for name, rows in groups.items() if "BM-10" in rows], [group] if group else [], (record_kind, ticked))
        self.assertEqual(
            next_line({**states, "BM-10": True}, {**index, "BM-10": "results"}),
            gates + " Frozen, Step 2 not yet recorded: OOD-11. No record yet: MV-124, MV-129, OOD-09. Merged, not yet on this page: BM-10.",
        )

        # 8) The line is bounded however many rows are open: the groups of open rows share one
        #    budget of names, and with no budget the line only counts.
        many_states = {**states, **{f"MV-{n}": False for n in range(140, 165)}}
        many_index = {**index, **{f"MV-{n}": "freeze" for n in range(140, 150)}, **{f"OOD-{n}": "results" for n in range(16, 22)}}
        many = build_dev_log.in_progress_rows(many_states, many_index, covered)
        self.assertEqual((len(many["frozen"]), len(many["open"]), len(many["uncovered"])), (11, 14, 6))
        self.assertEqual(
            build_dev_log.progress_line(many),
            " Frozen, Step 2 not yet recorded: MV-140, MV-141, MV-142, MV-143, MV-144, MV-145; +5 more."
            " No record yet: 14 rows."
            " Merged, not yet on this page: OOD-16, OOD-17, OOD-18; +3 more.",
        )
        self.assertEqual(
            build_dev_log.progress_line(many, 2),
            " Frozen, Step 2 not yet recorded: MV-140, MV-141; +9 more."
            " No record yet: 14 rows."
            " Merged, not yet on this page: OOD-16, OOD-17; +4 more.",
        )
        self.assertEqual(build_dev_log.progress_line(many, 0), " Not named here: 25 rows in progress, 6 merged results.")
        self.assertEqual(
            build_dev_log.progress_line({**many, "uncovered": []}, 0), " Not named here: 25 rows in progress."
        )
        self.assertEqual(build_dev_log.progress_line({k: [] for k in many}, 0), "")
        one = {**{k: [] for k in many}, "frozen": ["MV-140"], "open": ["MV-141"], "uncovered": ["OOD-16"]}
        self.assertEqual(build_dev_log.progress_line(one, 0), " Not named here: 2 rows in progress, 1 merged result.")
        self.assertEqual(
            build_dev_log.progress_line(one, 1),
            " Frozen, Step 2 not yet recorded: MV-140. No record yet: 1 row. Merged, not yet on this page: OOD-16.",
        )
        many_page = render(many_states, many_index)
        self.assertIn("; 25 rows in progress</h1>", many_page)
        self.assertEqual(build_dev_log.over_caps(many_page), [])

    def test_page_follows_a_moving_main_only_where_expected(self) -> None:
        # The failure that caused the revert of PR #1642, as a test: `main` moves, nothing goes red.
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            repo = _copy_fixture(tmp_path / "repo")
            res_a, page_a = self._build(repo, tmp_path / "a")

            # `main` moves: a results record merges, its row is ticked with a note, and a decision is recorded.
            (repo / "docs" / "discovery" / "fixture-ood11-results-r313.md").write_text(
                "# OOD-11 · Fixture run: Step 2 Results\n\n"
                "| Verdict axis | Verdict |\n| --- | --- |\n| `fixture_verdict` | **`fixture_outcome`** |\n\n`roc_auc = 0.4242`\n",
                encoding="utf-8",
            )
            self._mutate(
                repo,
                "docs/todo-01-experiments.md",
                (
                    (
                        "- [ ] **OOD-11** `[A]` Row.\n",
                        "- [x] **OOD-11** `[A]` Row.\n  - merged (fixture lane): `fixture_outcome`, `roc_auc = 0.4242`.\n",
                    ),
                ),
            )
            with (repo / "docs" / "decisions.md").open("a", encoding="utf-8") as handle:
                handle.write("\n## D-124 — A later ruling (2026-12-19)\n\n- **Decided:** Something new.\n")

            res_b, page_b = self._build(repo, tmp_path / "b")

            # Nothing fails, and the page changes only in the expected places: the count of rows in
            # progress (title and provenance), the in-progress line, the newest decision
            # (provenance), and the dynamic docs/todo-0*.md checkbox ratio (TL;DR and Table 1).
            expected_b = page_a
            for old, new in (
                ("; 5 rows in progress</h1>", "; 4 rows in progress</h1>"),
                ("audited; 5 rows in progress, no figures;", "audited; 4 rows in progress, no figures;"),
                (
                    " Frozen, Step 2 not yet recorded: OOD-11. No record yet: BM-10, MV-124, MV-129, OOD-09.",
                    " No record yet: BM-10, MV-124, MV-129, OOD-09. Merged, not yet on this page: OOD-11.",
                ),
                ("(D-111–D-123;", "(D-111–D-124;"),
            ):
                self.assertEqual(expected_b.count(old), 1, f"Expected {old!r} once on the first page")
                expected_b = expected_b.replace(old, new)
            self.assertEqual(expected_b.count("84/101"), 2, "Expected dynamic checkbox ratio twice (TL;DR + Table 1)")
            expected_b = expected_b.replace("84/101", "85/101")
            self.assertEqual(page_b, expected_b)
            self.assertNotEqual(page_b, page_a)
            # The coverage statement does not move by itself, and the new result's figure is not shown.
            self.assertEqual(res_b["covers_through"], res_a["covers_through"])
            self.assertEqual(build_dev_log.build_line(res_b), build_dev_log.build_line(res_a))
            for unaudited in ("0.4242", "fixture_outcome", "fixture_verdict"):
                self.assertNotIn(unaudited, page_b)

            # `main` moves again: the reconcile changes the backlog counts and a gate reads passed.
            self._mutate(
                repo,
                "docs/todo.md",
                (
                    ("| **Total** | | **500** | **420** | **50** | **30** | **200** |", "| **Total** | | **507** | **427** | **50** | **30** | **203** |"),
                    ("| G-03 | Embedding model | model default | ☐ |", "| G-03 | Embedding model | model default | passed |"),
                    ("): 3.41 USD after", "): 4.02 USD after"),
                ),
            )
            _res_c, page_c = self._build(repo, tmp_path / "c")
            for tok in (
                '<span class="v">203 / 507</span>40.0% · 304 open',
                '<span class="l">Gates</span><span class="v">1 / 12</span>',
                "<strong>Next:</strong> 1/12 gates read passed.",
                "$4.02 / $50.00 USD",
            ):
                self.assertIn(tok, page_c)
            # What the results say is untouched by docs/todo.md changes (still matches page_b).
            self.assertEqual(self._paragraph(page_c, "Newest results"), self._paragraph(page_b, "Newest results"))
            self.assertEqual(self._table_rows(page_c), self._table_rows(page_b))

            for page in (page_a, page_b, page_c):
                build_dev_log.check_privacy(page)
                counts = _page_counts(page)
                self.assertLessEqual(counts["bytes"], 12400)
                self.assertLessEqual(counts["words"], 1200)
                self.assertLessEqual(counts["prose"], 500)
                self.assertNotIn("n/a", page)
                self.assertNotIn("<strong>Course", page)

    def test_the_frozen_scheme_is_read_strictly_and_leaves_when_it_is_open_again(self) -> None:
        from scripts import build_dev_log

        rel = "docs/decisions.md"
        unchecked = "no person of this project has checked a label on a sentence"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            made = itertools.count()

            def page_with(pairs: tuple[tuple[str, str], ...] = (), later: str = "", row: str = "x") -> str:
                n = next(made)
                repo = _copy_fixture(tmp_path / f"repo-{n}")
                self._mutate(repo, rel, pairs)
                if row != "x":
                    self._mutate(repo, "docs/todo-09-corpus.md", (("- [x] **MV-127**", f"- [{row}] **MV-127**"),))
                with (repo / rel).open("a", encoding="utf-8") as handle:
                    handle.write(later)
                return self._build(repo, tmp_path / f"out-{n}")[1]

            def is_frozen(page: str) -> bool:
                """The line is on the page whole, first in the TL;DR, or not at all; the disclaimer is there once either way."""
                there = "<strong>Label scheme:</strong>" in page
                self.assertEqual(page.count(unchecked), int(not there))
                self.assertEqual(page.count("no person has checked its labels on a sentence"), int(there))
                if there:
                    self.assertIn('<h2>TL;DR</h2>\n<p><strong>Label scheme:</strong>', page)
                    self.assertNotIn(NOT_FROZEN, page)
                self.assertIn("0/12 gates read passed.", self._paragraph(page, "Next"))
                build_dev_log.check_privacy(page)
                self.assertEqual(build_dev_log.over_caps(page), [])
                return there

            # 1) What a first-time reader learns: it is frozen, what is in it, and in the same breath what
            #    that does not mean. In plain words: no identifier of a label.
            page = page_with()
            self.assertTrue(is_frozen(page))
            said = self._paragraph(page, "Label scheme")
            self.assertEqual(said, FIXTURE_SCHEME)
            self.assertIsNone(re.search(r"[a-z0-9]+_[a-z0-9_]+", said))
            # The decision counts, not the checkbox of the row.
            self.assertTrue(is_frozen(page_with(row=" ")))

            # 2) The counts and the id are read, not typed.
            nine = page_with(
                (
                    ("## D-161 —", "## D-171 —"),
                    ("the eight roles in wording M;", "the nine roles in wording M;"),
                    ("the seven trained marks", "the six trained marks"),
                    ("`hedged`, ", ""),
                    ("beside the two roles", "beside the three roles"),
                )
            )
            self.assertEqual(
                self._paragraph(nine, "Label scheme"),
                FIXTURE_SCHEME.replace("D-161", "D-171").replace("eight roles, eight marks", "nine roles, seven marks").replace("two roles", "three roles"),
            )

            # 3) A wanted line is absent or says something else: the build stops and names file and line.
            for pair, wanted in (
                (('operator ruling "As', 'planner "As'), "operator ruling"),
                (("**In force from this decision:**", "**Not in force:**"), "In force from this decision"),
                (("the scheme is frozen: the eight", "the scheme is nearly frozen: the eight"), "the scheme is frozen"),
                (("the eight roles in wording M;", "the eight roles in wording C2;"), "roles in wording M"),
                (("the seven trained marks in", "the marks in"), "trained marks in their present wording"),
                (("`hedged`, ", ""), "one count of trained marks (seven), found 6 names"),
                (("the seven trained marks", "the many trained marks"), "one count of trained marks (many)"),
                (("`states_own_conclusion` in MV-128's", "`states_own_conclusion` in another"), "states_own_conclusion"),
                (("and not trained;", "and trained;"), "epistemic_certainty"),
                (("no `scope_or_limitation`.", "`scope_or_limitation`."), "scope_or_limitation"),
                (("needs the operator", "needs nobody"), "needs the operator"),
                (("one person accepted definitions with examples.", "people judged it."), "one person accepted"),
                (("No person has checked a label on a sentence.", "Labels were checked."), "No person has checked"),
                (('with "weak" beside the two roles of D-151', "unchanged"), "weak"),
                # The row is ticked and no decision freezes the scheme.
                (("The label scheme is frozen:", "The label scheme is discussed:"), "The label scheme is frozen"),
            ):
                with self.subTest(wanted=wanted), self.assertRaises(SystemExit) as ctx:
                    page_with((pair,))
                message = str(ctx.exception)
                self.assertTrue(message.startswith(f"dev-log: {rel}: wanted "), message)
                self.assertIn(wanted, message.replace("\\", ""))
                self.assertIn("build stops", message)

            # 4) A later decision says that the scheme is open again, in its heading or in its text: the line
            #    leaves the page by parsing alone. The page says "not frozen yet" when its row is open too.
            def ruling(number: int, heading: str, text: str = "Fixture.") -> str:
                return f"\n## D-{number} — {heading} (2026-12-28, operator ruling)\n\n- **Decided:** {text}\n"

            reopened = ruling(170, "The label scheme is open again")
            for later in (
                reopened,
                ruling(170, "A wording changes", "The operator has ruled: the **scheme is open again**."),
                ruling(170, "The operator reopens the label scheme"),
                ruling(170, "A new mark", "The scheme is no longer frozen."),
                ruling(170, "A new mark", "Nothing stays as it was, the scheme is not frozen."),
                ruling(170, "The freeze of D-161 is lifted"),
                # Finding 1 of the review of PR #1703: the plain ways it found that left a false line.
                ruling(170, "The freeze of the label scheme is lifted"),
                ruling(170, "The label scheme is open"),
                ruling(170, "A new mark", "The scheme has been reopened."),
                ruling(170, "A new mark", "The scheme was reopened by the operator."),
                ruling(170, "A new mark", "The operator opens the scheme again."),
                ruling(170, "A new mark", "This overturns D-161."),
                ruling(170, "A new mark", "D-161 no longer holds."),
                # Finding 1 of the review of PR #1708: the past tense, "superseded" and the active forms.
                ruling(170, "A new mark", "D-161 was overturned by the operator."),
                ruling(170, "A new mark", "The operator overturned D-161."),
                ruling(170, "A new mark", "D-161 is superseded."),
                ruling(170, "A new mark", "The freeze of the label scheme has been lifted."),
                ruling(170, "A new mark", "The operator lifts the freeze of the label scheme."),
                ruling(170, "A new mark", "The scheme was opened again."),
                ruling(170, "A new mark", "This supersedes D-161."),
                ruling(170, "A new mark", "The operator withdrew the freeze of D-161."),
                # Finding 2 of the review of PR #1713: replaced, rescinded, no longer in force, and the scheme "of D-161".
                ruling(170, "A new mark", "This decision replaces D-161."),
                ruling(170, "A new mark", "D-161 is rescinded."),
                ruling(170, "A new mark", "The scheme's freeze is lifted."),
                ruling(170, "A new mark", "The label scheme of D-161 is open again."),
                ruling(170, "A new mark", "The label scheme of D-161 was reopened."),
                ruling(170, "A new mark", "D-161 is no longer in force."),
                ruling(170, "A new mark", "D-161 no longer applies."),
            ):
                with self.subTest(open_again=later):
                    page = page_with(later=later)
                    self.assertFalse(is_frozen(page))
                    self.assertNotIn("frozen yet", page)
            self.assertIn(NOT_FROZEN, self._paragraph(page_with(later=reopened, row=" "), "Next"))

            # 5) It stays when a later decision says nothing of the kind, only names the condition or denies
            #    it, when an older decision said it, and when a still later decision freezes the scheme anew.
            for later in (
                ruling(170, "One test of one candidate mark", "The only exception to D-161; a mark may be added."),
                ruling(170, "A condition", "If the scheme is open again, the labels are read again."),
                ruling(170, "A denial", "This does not reopen the scheme. Holds of D-132 stay until the scheme is not frozen."),
                ruling(160, "Two marks are open, so the scheme is not frozen"),
                # What was so before the freeze, and what the scheme is open to, do not open it.
                ruling(170, "A look back", "Before that ruling the scheme was not frozen, and the freeze of D-132 is lifted."),
                ruling(170, "A question", "The scheme is open to criticism. This does not overturn D-161, and D-160 no longer holds."),
                ruling(170, "A condition", "Until the scheme has been reopened, or once D-161 is lifted, nothing is trained."),
                ruling(170, "Other holds", "D-161 lifted the holds of D-132, and D-164 supersedes D-160. D-161 has not been lifted."),
                ruling(170, "A denial", "Nobody lifted the freeze of the label scheme, and the operator never overturned D-161."),
            ):
                with self.subTest(still_frozen=later):
                    self.assertTrue(is_frozen(page_with(later=later)))
            again = page_with(later=reopened + _FIXTURE_FREEZE.replace("## D-161", "## D-172"))
            self.assertTrue(is_frozen(again))
            self.assertEqual(self._paragraph(again, "Label scheme"), FIXTURE_SCHEME.replace("D-161", "D-172"))

    def test_the_marks_to_train_follow_the_decision_that_ends_mv136(self) -> None:
        # D-162: a later decision holds exactly one whole line, "Mark-Added: ..." or "Mark-Dropped: ...",
        # under a heading of its own. Every ruling here is invented.
        from scripts import build_dev_log

        rel = "docs/decisions.md"
        added, dropped = (f"Mark-{end}: states_a_limitation" for end in ("Added", "Dropped"))

        def ruling(line: str, number: int = 170, heading: str = "MV-136 has ended") -> str:
            return f"\n## D-{number} — {heading} (2026-12-28, planner)\n\n- **Decided:** Fixture.\n\n```text\n{line}\n```\n"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            made = itertools.count()

            def page_with(later: str, pairs: tuple[tuple[str, str], ...] = ()) -> str:
                n = next(made)
                repo = _copy_fixture(tmp_path / f"repo-{n}")
                self._mutate(repo, rel, pairs)
                with (repo / rel).open("a", encoding="utf-8") as handle:
                    handle.write(later)
                page = self._build(repo, tmp_path / f"out-{n}")[1]
                build_dev_log.check_privacy(page)
                return page

            def scheme(later: str, pairs: tuple[tuple[str, str], ...] = ()) -> str:
                return self._paragraph(page_with(later, pairs), "Label scheme")

            # 1) The three states. Nothing else on the page moves but the newest decision in the pointer: what the
            #    page says of MV-136's result is read from its record and row, not from this line.
            now = page_with("")
            self.assertEqual(self._paragraph(now, "Label scheme"), FIXTURE_SCHEME)
            for line, said in ((added, FIXTURE_SCHEME_ADDED), (dropped, FIXTURE_SCHEME)):
                with self.subTest(end=line):
                    page = page_with(ruling(line))
                    self.assertEqual(self._paragraph(page, "Label scheme"), said)
                    self.assertEqual(page, now.replace(FIXTURE_SCHEME, said).replace("(D-111–D-123;", "(D-111–D-170;"))
                    self.assertIsNone(re.search(r"states_a_limitation|Mark-(?:Added|Dropped)", page))

            # 2) Only a whole line of a decision counts: a sentence that names the line decides nothing.
            for text in (f"The planner will write `{added}` or `{dropped}`.", f"`{added}`", added + "s", "Mark-Added: another_mark"):
                with self.subTest(no_line=text):
                    self.assertEqual(scheme(ruling(text)), FIXTURE_SCHEME)

            # 3) Two such lines, both ends, or a line with a space too many: the build stops, as MV-135's fit does.
            for label, later in (
                ("both", ruling(added + "\n" + dropped)),
                ("twice", ruling(added) + ruling(added, 171)),
                ("changed", ruling(added) + ruling(dropped, 171)),
                ("space", ruling(" " + added)),
                ("space-after", ruling(dropped + " ")),
            ):
                with self.subTest(unclear=label):
                    with self.assertRaises(SystemExit) as ctx:
                        page_with(later)
                    message = str(ctx.exception)
                    self.assertTrue(message.startswith(f"dev-log: {rel}: wanted "), message)
                    for wanted in (added, dropped, "build stops"):
                        self.assertIn(wanted, message)

            # 4) The same line under the heading that freezes the scheme. A freeze that names the mark among
            #    the trained ones has counted it already; one that does not, has not.
            freeze = _FIXTURE_FREEZE.replace("## D-161", "## D-170")
            self.assertEqual(scheme(freeze + f"\n{added}\n"), FIXTURE_SCHEME_ADDED.replace("(D-161)", "(D-170)"))
            listed = freeze.replace("the seven trained marks in", "the eight trained marks in").replace("`hedged`, ", "`hedged`, `states_a_limitation`, ")
            self.assertEqual(listed.count("`states_a_limitation`"), 1)
            for later in (listed, listed + f"\n{added}\n"):
                self.assertEqual(scheme(later), FIXTURE_SCHEME_ADDED.replace("(D-161)", "(D-170)"))
            self.assertEqual(scheme(ruling(added) + listed.replace("## D-170", "## D-171")), FIXTURE_SCHEME_ADDED.replace("(D-161)", "(D-171)"))
            with self.assertRaises(SystemExit) as ctx:  # named as trained and dropped at once
                page_with(listed + f"\n{dropped}\n")
            self.assertIn("states_a_limitation", str(ctx.exception))

            # 5) A scheme that is open again has no line, so it has no count either.
            page = page_with(ruling(added) + "\n## D-171 — The label scheme is open again (2026-12-29, operator ruling)\n\n- **Decided:** Fixture.\n")
            self.assertNotIn("<strong>Label scheme:</strong>", page)
            self.assertNotIn("marks to train", page)

            # 6) Results records, ticked rows and either line land together: nothing fails, every open row is
            #    still named, and no figure of a result without a reader is shown.
            for line in ("", added, dropped):
                with self.subTest(landed=line):
                    repo = _copy_fixture(tmp_path / f"landed-{line[5:9]}")
                    for item in ("MV-155", "MV-156", "MV-157", "MV-158", "OOD-11"):
                        name = f"fixture-{item.lower()}-results-r313.md"
                        (repo / "docs" / "discovery" / name).write_text(f"# {item} · Fixture run: Step 2 Results\n\n`kappa = 0.4242`\n", encoding="utf-8")
                    with (repo / "docs" / "todo-09-corpus.md").open("a", encoding="utf-8") as handle:
                        handle.write("".join(f"- [x] **{item}** `[A]` Row.\n  - merged: `kappa = 0.4242`.\n" for item in ("MV-155", "MV-156", "MV-157", "MV-158")))
                    with (repo / rel).open("a", encoding="utf-8") as handle:
                        handle.write(ruling(line))
                    fitted = self._build(repo, tmp_path / f"landed-fitted-{line[5:9]}")[1]
                    self.assertEqual(build_dev_log.over_caps(fitted), [])
                    self.assertNotIn("0.4242", fitted)
                    with self._room_for_names():
                        page = self._build(repo, tmp_path / f"landed-out-{line[5:9]}")[1]
                    self.assertEqual(self._paragraph(page, "Label scheme"), FIXTURE_SCHEME_ADDED if line == added else FIXTURE_SCHEME)
                    self.assertIn(
                        " No record yet: BM-10, MV-124, MV-129, OOD-09. Merged, not yet on this page: MV-155, MV-156, MV-157; +2 more.",
                        self._paragraph(page, "Next"),
                    )
                    self.assertNotIn("0.4242", page)
                    expected_rows = {k: v.replace("84/101", "88/105") for k, v in self._table_rows(now).items()}
                    self.assertEqual(self._table_rows(page), expected_rows)

    def test_no_course_line_and_the_newest_ruling_stays_in_the_pointer(self) -> None:
        # Finding 5 of the review of PR #1650: the Course line named the three newest rulings by id
        # ("newest rulings D-123, D-124, D-125.") and told a reader nothing. It is dropped. A
        # clause a reader could use cannot be derived: the rulings the page's rule selects are
        # recorded as headings of 150 to 330 characters about how rounds are run, a typed clause
        # goes stale unseen (findings 4 and 5 of the review of PR #1647), and the page has no room
        # for either. The newest ruling is not silently absent: the provenance pointer names the
        # range of rulings the rule selects (ids from 100) and follows `docs/decisions.md`.
        from scripts import build_dev_log

        todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        readings = build_dev_log.parse_audited_readings(DOCS, strict=True)
        decisions_src = (DOCS / "docs" / "decisions.md").read_text(encoding="utf-8")

        def render(src: str) -> str:
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "decisions.md"
                path.write_text(src, encoding="utf-8")
                return build_dev_log.render_html(todo_data, build_dev_log.parse_decisions_md(path, min_id=100), readings)

        def tldr_labels(page: str) -> list[str]:
            abstract_m = re.search(r'<section class="abstract" data-nonum>(.*?)</section>', page, flags=re.DOTALL)
            assert abstract_m is not None
            return re.findall(r"<p><strong>([^<:]+):?</strong>", abstract_m.group(1))

        # 1) The pinned state: the TL;DR has its three parts and no course line in any form.
        page = render(decisions_src)
        self.assertEqual(tldr_labels(page), ["Label scheme", "Newest results", "Next"])
        for gone in ("Course", "newest rulings"):
            self.assertNotIn(gone, page)
        self.assertIn("<code>docs/decisions.md</code> (D-111–D-123;", page)

        # 2) A later decision is in the pointer at the next build, with no change to the builder.
        #    Nothing else on the page moves.
        later = render(decisions_src + "\n## D-124 — Later (2026-12-19)\n\n- **Decided:** Later.\n")
        self.assertEqual(later, page.replace("(D-111–D-123;", "(D-111–D-124;"))
        much_later = render(
            decisions_src
            + "".join(f"\n## D-{n} — Later (2026-12-2{n - 130})\n\n- **Decided:** Later.\n" for n in (131, 132, 133, 134))
        )
        self.assertEqual(much_later, page.replace("(D-111–D-123;", "(D-111–D-134;"))

        # 3) A checkout that ends earlier names what it holds; with no decision the rule selects
        #    the page still builds, without a course line.
        early = render(decisions_src[: decisions_src.index("\n## D-123 ")] + "\n")
        self.assertEqual(early, page.replace("(D-111–D-123;", "(D-111–D-122;"))
        none = render("# Decisions (fixture)\n\n## D-050 — An old ruling (2026-12-01)\n\n- **Ruling:** Old.\n")
        self.assertEqual(tldr_labels(none), ["Newest results", "Next"])
        self.assertNotIn("Course", none)

        # 4) Nothing about a ruling is typed, and nothing of the line is left in the builder.
        for name in ("_COURSE", "_COURSE_NEWEST"):
            self.assertFalse(hasattr(build_dev_log, name), name)
        builder_src = BUILDER_SRC.read_text(encoding="utf-8")
        for clause in (
            "<strong>Course",
            "newest rulings",
            "this log is rebuilt as results merge",
            "trains without the public top-up",
            "a freeze runs from the tree it pinned",
        ):
            self.assertNotIn(clause, builder_src)

    def test_worst_case_moving_state_stays_inside_the_caps(self) -> None:
        import datetime as dt

        from scripts import build_dev_log

        todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
        readings = build_dev_log.parse_audited_readings(DOCS, strict=True)
        states = build_dev_log.parse_row_states(DOCS)
        index = build_dev_log.parse_record_index(DOCS)
        # The builder counts as the tests do, so the caps it keeps are the caps asserted here.
        self.assertEqual(build_dev_log.PAGE_CAPS, {"bytes": 12400, "words": 1200, "prose": 500})

        def history(days: int, total: int) -> list[dict[str, object]]:
            start = dt.date(2026, 9, 1)
            return [
                {"date": (start + dt.timedelta(days=i)).isoformat(), "total": total + 9 * i, "done": total // 3 + 7 * i, "open": total - total // 3 + 2 * i}
                for i in range(days)
            ]

        def page_of(todo: dict, hist: list, row_states: dict[str, bool], record_index: dict[str, str], **kwargs) -> str:
            page = build_dev_log.render_html(
                todo, decisions, readings, backlog_history=hist, built_at=self._STAMP, record_index=record_index, row_states=row_states, **kwargs
            )
            build_dev_log.check_privacy(page)
            self.assertEqual(build_dev_log.page_counts(page), _page_counts(page))
            return page

        # 1) The pinned state with a backlog history of the usual length (the pinned checkout has
        #    no `.git`, so its own build draws one point): at least 250 B under the 12,400 B cap,
        #    with every row named.
        usual_page = page_of(todo_data, history(25, 300), states, index)
        usual = _page_counts(usual_page)
        self.assertLessEqual(usual["bytes"], 12150, f"headroom {12400 - usual['bytes']} B")
        self.assertLessEqual(usual["words"], 1200)
        self.assertLessEqual(usual["prose"], 500)
        self.assertEqual(self._paragraph(usual_page, "Next"), FIXTURE_NEXT)
        # The same margin holds for the state `main` moves into while a lane runs: one row gets a
        # page record, and one result merges before the page has a reader for it.
        # So it does once a decision has added MV-136's mark, which puts more words into the scheme line.
        ended = {"id": "D-170", "heading": "MV-136 has ended", "body": "Mark-Added: states_a_limitation"}
        with_mark = [*decisions, {**decisions[-1], **ended}]
        added_page = build_dev_log.render_html(
            todo_data, with_mark, readings, backlog_history=history(25, 300), built_at=self._STAMP, record_index=index, row_states=states
        )
        self.assertEqual(self._paragraph(added_page, "Label scheme"), FIXTURE_SCHEME_ADDED)
        self.assertEqual(self._paragraph(added_page, "Next"), FIXTURE_NEXT)
        self.assertLessEqual(_page_counts(added_page)["bytes"], 12150)
        self.assertLessEqual(_page_counts(added_page)["prose"], 500)
        moved_index = {**index, "MV-124": "page", "OOD-11": "results"}
        moved_page = page_of(todo_data, history(25, 300), states, moved_index)
        self.assertEqual(
            self._paragraph(moved_page, "Next"),
            " 0/12 gates read passed. Page record, no Step 2 run: MV-124. No record yet: BM-10, MV-129, OOD-09."
            " Merged, not yet on this page: OOD-11.",
        )
        moved = _page_counts(moved_page)
        self.assertLessEqual(moved["bytes"], 12150, f"headroom {12400 - moved['bytes']} B")
        self.assertLessEqual(moved["prose"], 500)

        # 2) Finding 6 of the review of PR #1647: the wordiest state the builder can produce. It
        #    is searched for, not assumed: every mix of sizes of the five groups of the line, with
        #    the longest row ids. The wordiest line has all five labels, every name its budgets
        #    allow and a count of the rest in each group that can still show one.
        ids = {
            "frozen": [f"MV-{n}" for n in range(140, 150)],
            "page": [f"MV-{n}" for n in range(150, 160)],
            "other": [f"MV-{n}" for n in range(160, 170)],
            "open": [f"MV-{n}" for n in range(170, 180)],
            "uncovered": [f"MV-{n}" for n in range(180, 190)],
        }
        sizes = (0, 1, 2, 3, 4, 6, 7, 10)

        def words(line: str) -> int:
            return len(line.split())

        mixes = [dict(zip(ids, mix)) for mix in itertools.product(sizes, repeat=len(ids))]
        lines = {tuple(mix.values()): build_dev_log.progress_line({g: ids[g][:n] for g, n in mix.items()}) for mix in mixes}
        most = max(words(line) for line in lines.values())
        wordiest = max(lines, key=lambda mix: (words(lines[mix]), len(lines[mix])))
        self.assertEqual(words(lines[wordiest]), most)
        for label in (*(label for _g, label in build_dev_log._PROGRESS_GROUPS), build_dev_log._MERGED_LABEL):
            self.assertIn(f" {label}: ", lines[wordiest])
        self.assertGreaterEqual(lines[wordiest].count(" more."), 2)
        fixture_line = FIXTURE_NEXT.removeprefix(" 0/12 gates read passed.")
        self.assertGreater(most, 2 * words(fixture_line))

        def state_of(mix: tuple[int, ...]) -> tuple[dict[str, bool], dict[str, str]]:
            kinds = {"frozen": "freeze", "page": "page", "other": "other", "open": "", "uncovered": "results"}
            row_states = dict(states)
            record_index = {k: v for k, v in index.items() if not build_dev_log._watched(k) or v == "results"}
            for item in list(row_states):
                if build_dev_log._watched(item) and not row_states[item] and index.get(item) != "results":
                    row_states[item] = True  # the pinned state's own open rows are closed: the mix is the whole line
            for (group, kind), n in zip(kinds.items(), mix):
                for item in ids[group][:n]:
                    row_states[item] = False
                    if kind:
                        record_index[item] = kind
            return row_states, record_index

        big_todo = {**todo_data, "total_tasks": 2071, "done_tasks": 1233, "spend_usd": "49.99"}
        long_history = history(120, 1000)
        row_states, record_index = state_of(wordiest)
        self.assertEqual(
            build_dev_log.progress_line(build_dev_log.in_progress_rows(row_states, record_index, {r["item"] for r in readings})),
            lines[wordiest],
        )
        forced = page_of(big_todo, long_history, row_states, record_index, rows_named=build_dev_log._MAX_ROWS_NAMED)
        self.assertIn(html.escape(lines[wordiest]), forced)
        # With every name the budgets allow, that line is the whole difference to the usual page.
        self.assertEqual(_page_counts(forced)["prose"], usual["prose"] - words(fixture_line) + most)
        # The page the builder gives for that state is inside every cap, and it names as many
        # rows as fit: the next larger budget of names would pass a cap.
        worst_page = page_of(big_todo, long_history, row_states, record_index)
        worst = _page_counts(worst_page)
        self.assertLessEqual(worst["bytes"], 12400, f"worst case is {worst['bytes']} B")
        self.assertLessEqual(worst["words"], 1200)
        self.assertLessEqual(worst["prose"], 500, f"worst case has {worst['prose']} prose words")
        budgets = [
            n
            for n in range(build_dev_log._MAX_ROWS_NAMED, -1, -1)
            if page_of(big_todo, long_history, row_states, record_index, rows_named=n) == worst_page
        ]
        self.assertTrue(budgets, "the page is one of the forms of the line")
        if budgets[0] < build_dev_log._MAX_ROWS_NAMED:
            over = page_of(big_todo, long_history, row_states, record_index, rows_named=budgets[0] + 1)
            self.assertNotEqual(build_dev_log.over_caps(over), [])
        self.assertIn(f"; {sum(wordiest[:4])} rows in progress</h1>", worst_page)

        # 3) Every mix, not only the wordiest: the page of each is inside the caps, with the
        #    largest backlog figures and the longest history.
        for mix in itertools.product((0, 1, 7), repeat=len(ids)):
            row_states, record_index = state_of(mix)
            for ruled in (decisions, with_mark):
                page = build_dev_log.render_html(
                    big_todo, ruled, readings, backlog_history=long_history, built_at=self._STAMP, record_index=record_index, row_states=row_states
                )
                self.assertEqual(build_dev_log.over_caps(page), [], f"mix {mix}")
        # The shortest form of the line is always there to fall back on, and it fits.
        shortest = page_of(big_todo, long_history, *state_of((10,) * 5), rows_named=0)
        self.assertIn(" Not named here: 40 rows in progress, 10 merged results.", shortest)
        self.assertEqual(build_dev_log.over_caps(shortest), [])

    def _check_progress_line(
        self, page: str, states: dict[str, bool], index: dict[str, str], covered: set[str]
    ) -> list[str]:
        """The in-progress line of `page` accounts for every row it is due; returns the rows in progress.

        A group without a row is left out of the line (LP-26). The line has two forms: it names rows
        under the label of their group and counts the rest, or, at its shortest, it only counts.
        """
        from scripts import build_dev_log

        progress = build_dev_log.in_progress_rows(states, index, covered)
        in_order = [item for group, _label in build_dev_log._PROGRESS_GROUPS for item in progress[group]]
        # Which rows are due is said here once more, so that a sorting that forgets one is seen.
        watched = {item for item in {*states, *index} if build_dev_log._watched(item)}
        merged = {item for item in watched if index.get(item) == "results"}
        is_open = {item for item in watched - merged - build_dev_log._HELD_ROWS if states.get(item) is False}
        self.assertEqual(sorted(in_order), sorted(is_open))
        self.assertEqual(sorted(progress["uncovered"]), sorted(merged - covered))

        next_p = self._paragraph(page, "Next")
        shortest = re.search(r" Not named here: ([^.]*)\.", next_p)
        if shortest:
            counts = {noun: int(n) for n, noun in re.findall(r"(\d+) (row|merged result)s?\b", shortest.group(1))}
            due = {"row": len(is_open), "merged result": len(merged - covered)}
            self.assertEqual(counts, {noun: n for noun, n in due.items() if n})
        named: list[str] = []
        kinds = {"frozen": "freeze", "page": "page", "other": "other", "open": None, "uncovered": "results"}
        for group, label in (*build_dev_log._PROGRESS_GROUPS, ("uncovered", build_dev_log._MERGED_LABEL)):
            seg_m = re.search(rf" {label}: ([^.]*)\.", next_p)
            self.assertEqual(seg_m is not None, bool(progress[group]) and not shortest, label)
            if seg_m is None:
                continue
            items = re.findall(r"(?:BM|MV|OOD)-\d+", seg_m.group(1))
            rest = re.search(r"\+(\d+) more$|^(\d+) rows?$", seg_m.group(1))
            self.assertEqual(len(items) + int(rest.group(1) or rest.group(2) if rest else 0), len(progress[group]), label)
            self.assertTrue(set(items) <= set(progress[group]), label)
            for item in items:
                self.assertEqual(index.get(item), kinds[group], f"{item} stands under {label!r}")
                if group != "uncovered":
                    named.append(item)
                    self.assertIs(states.get(item), False, f"{item} is shown as in progress but is not an open tracked row")
        self.assertLessEqual(len(named), build_dev_log._MAX_ROWS_NAMED)
        self.assertEqual(sorted(named), sorted(set(named)))
        return in_order

    def test_an_empty_group_is_left_out_in_every_form_of_the_line_and_a_dropped_row_is_caught(self) -> None:
        # LP-26: the only row with a record of another kind got its results record, and the page was
        # so full that the line took its shortest form. The group was rightly empty, and the live
        # test failed. Here the same move is made on the pinned state, in both forms of the line.
        from unittest import mock

        from scripts import build_dev_log

        covered = {entry["item"] for entry in build_dev_log._READING_CATALOG}
        named, shortest = build_dev_log._MAX_ROWS_NAMED, 0
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            repo = _copy_fixture(tmp_path / "repo")
            discovery = repo / "docs" / "discovery"

            def check(form: int, out: str) -> tuple[str, list[str]]:
                states, index = build_dev_log.parse_row_states(repo), build_dev_log.parse_record_index(repo)
                with mock.patch.object(build_dev_log, "_MAX_ROWS_NAMED", form), self._room_for_names():
                    _res, page = self._build(repo, tmp_path / out)
                    return self._paragraph(page, "Next"), self._check_progress_line(page, states, index, covered)

            def lost(form: int, out: str, **broken: object) -> None:
                with mock.patch.multiple(build_dev_log, **broken), self.assertRaises(AssertionError):
                    check(form, out)

            (discovery / "fixture-mv129-advice-r313.md").write_text("# MV-129 · Fixture advice\n", encoding="utf-8")
            (discovery / "fixture-mv124-page-r313.md").write_text("# MV-124 · Fixture page\n", encoding="utf-8")
            rows = ["OOD-11", "MV-124", "MV-129", "BM-10", "OOD-09"]
            line, in_order = check(named, "before-named")
            self.assertIn(" Record of another kind: MV-129.", line)
            self.assertEqual(in_order, rows)
            self.assertEqual(check(shortest, "before-shortest"), (" 0/12 gates read passed. Not named here: 5 rows in progress.", rows))

            (discovery / "fixture-mv129-results-r313.md").write_text("# MV-129 · Fixture run: Step 2 Results\n", encoding="utf-8")
            rows.remove("MV-129")
            line, in_order = check(named, "after-named")
            self.assertNotIn("Record of another kind", line)
            self.assertEqual(in_order, rows)
            self.assertEqual(
                check(shortest, "after-shortest"),
                (" 0/12 gates read passed. Not named here: 4 rows in progress, 1 merged result.", rows),
            )

            # A builder that loses a row is caught in both forms: a line that leaves one out (each
            # group, and the merged results), and a sorting of the rows that forgets one.
            line_of, sort_of = build_dev_log.progress_line, build_dev_log.in_progress_rows
            for form in (named, shortest):
                for group in ("frozen", "page", "open", "uncovered"):
                    with self.subTest(form=form, lost=group):
                        lost(
                            form,
                            f"line-{form}-{group}",
                            progress_line=lambda progress, names: line_of({**progress, group: progress[group][1:]}, names),
                        )
                        lost(
                            form,
                            f"sort-{form}-{group}",
                            in_progress_rows=lambda *args: {**(rows := sort_of(*args)), group: rows[group][1:]},
                        )

    def test_live_build_holds_what_stays_true_when_main_moves(self) -> None:
        # The one test that builds from the live checkout (D-123 item 6). It asserts shape, caps,
        # privacy and agreement of the page with the parser at this moment. It holds no literal of
        # the docs' state: a later merge of a result, a row note or a decision cannot fail it
        # unless the builder is wrong.
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(REPO_ROOT, tmp_path / "live")
            build_json_text = (tmp_path / "live" / "build.json").read_text(encoding="utf-8")
        self.assertIn("build_dev_log", _LIVE_READS, "the guard's recorder saw this build of the live checkout")

        # The build succeeded, inside the caps, with nothing private and no placeholder.
        counts = _page_counts(page)
        self.assertLessEqual(counts["bytes"], 12400, f"live page is {counts['bytes']} B")
        self.assertLessEqual(counts["words"], 1200)
        self.assertLessEqual(counts["prose"], 500, f"live page has {counts['prose']} prose words")
        self.assertEqual(build_dev_log.over_caps(page), [])
        build_dev_log.check_privacy(page)
        build_dev_log.check_privacy(build_json_text)
        self.assertNotIn("n/a", page)

        # The build line is well-formed and agrees with build.json and the page.
        line_m = re.fullmatch(
            r"dev-log built (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) covers-through (((?:BM|MV|OOD|D|LY|IR|VF)-\d+)(?: Part \d+[a-z]?)?|G-\d+ passed)",
            build_dev_log.build_line(res),
        )
        self.assertIsNotNone(line_m)
        assert line_m is not None
        covers = line_m.group(2)
        covers_row = line_m.group(3) or covers
        self.assertEqual(json.loads(build_json_text), {"built_utc": self._STAMP, "covers_through": covers})
        self.assertIn(f"<h1>Audited through {covers}; ", page)
        self.assertIn(f"<div><dt>Built</dt><dd>{self._STAMP}</dd></div>", page)

        # The row or decision named by "covers-through" has a tracked record.
        catalog = {
            key: entry["path"]
            for entry in build_dev_log._READING_CATALOG
            for key in (entry["item"], entry.get("covers"))
            if key
        }
        self.assertIn(covers_row, catalog)
        self.assertTrue((REPO_ROOT / catalog[covers_row]).is_file(), f"{covers_row}: {catalog[covers_row]} is not in the checkout")
        index = build_dev_log.parse_record_index(REPO_ROOT)
        if covers_row.startswith("D-"):
            live_decision_ids = {d["id"] for d in build_dev_log.parse_decisions_md(REPO_ROOT / "docs" / "decisions.md", min_id=100)}
            self.assertIn(covers_row, live_decision_ids)
        elif covers_row.startswith("G-") and covers_row.endswith(" passed"):
            self.assertIn("passed", (REPO_ROOT / catalog[covers_row]).read_text(encoding="utf-8").lower())
        elif covers_row.startswith("LY-") and catalog[covers_row].endswith(".json"):
            payload = json.loads((REPO_ROOT / catalog[covers_row]).read_text(encoding="utf-8"))
            self.assertIs(payload.get("all_passed"), True)
            self.assertEqual(payload.get("expert_count"), 0)
        elif covers_row.startswith("IR-") and catalog[covers_row].endswith(".md"):
            ir_text = (REPO_ROOT / catalog[covers_row]).read_text(encoding="utf-8")
            self.assertIn("PASS (< 100 ms)", ir_text)
            self.assertIn("expert_count = 0", ir_text)
        elif covers_row.startswith("VF-") and catalog[covers_row].endswith(".json"):
            payload = json.loads((REPO_ROOT / catalog[covers_row]).read_text(encoding="utf-8"))
            self.assertIs(payload.get("all_passed"), True)
            self.assertEqual(payload.get("provenance", {}).get("expert_count"), 0)
        else:
            self.assertEqual(index.get(covers_row), "results")
        for path in catalog.values():
            self.assertTrue((REPO_ROOT / path).is_file(), f"The page claims a record that is absent: {path}")

        # The counts on the page equal what the parser reads from docs/todo.md at this moment.
        todo = build_dev_log.parse_todo_md(REPO_ROOT / "docs" / "todo.md")
        self.assertGreater(todo["total_tasks"], 0)
        self.assertGreater(len(todo["gates"]), 0)
        done, total = todo["done_tasks"], todo["total_tasks"]
        self.assertIn(f'<span class="v">{done} / {total}</span>', page)
        self.assertIn(f"% · {total - done} open</div>", page)
        self.assertIn('<span class="lbl">Figure 2.</span> docs/todo.md.</figcaption>', page)
        passed = sum(
            1 for g in todo["gates"] if "passed" in g["status"].lower() and "not passed" not in g["status"].lower()
        )
        self.assertIn(f'<span class="l">Gates</span><span class="v">{passed} / {len(todo["gates"])}</span>', page)
        self.assertNotIn("<dt>Gates</dt>", page)
        self.assertIn(f"<strong>Next:</strong> {passed}/{len(todo['gates'])} gates read passed.", page)

        # No row is shown as in progress whose results record exists; each one is an open tracked
        # row, and it stands under the label of the kind of record the checkout holds for it.
        states = build_dev_log.parse_row_states(REPO_ROOT)
        in_order = self._check_progress_line(page, states, index, set(catalog))
        live_decisions = build_dev_log.parse_decisions_md(REPO_ROOT / "docs" / "decisions.md", min_id=100)
        freeze = build_dev_log.frozen_scheme(live_decisions)
        is_frozen = freeze is not None and not build_dev_log.scheme_reopened(live_decisions, freeze)
        self.assertEqual("<strong>Label scheme:</strong> frozen by the operator" in page, is_frozen)
        self.assertEqual(NOT_FROZEN in self._paragraph(page, "Next"), not is_frozen and states["MV-127"] is False)
        self.assertIn(f"; {len(in_order)} rows in progress</h1>", page)
        # Each newest result on the page comes from a record in the checkout (shape only, no figure).
        for item in re.findall(r"\(((?:BM|MV|OOD)-\d+)\):", self._paragraph(page, "Newest results")):
            self.assertEqual(index.get(item), "results")
        # The page has no course line; the newest decision the checkout holds closes the range
        # of rulings in the provenance pointer (shape only).
        self.assertNotIn("<strong>Course", page)
        decisions = build_dev_log.parse_decisions_md(REPO_ROOT / "docs" / "decisions.md", min_id=100)
        self.assertIn(f"<code>docs/decisions.md</code> (D-111–{decisions[-1]['id']};", page)
        # The frozen verdict names of OOD-04, OOD-05, MV-125, OOD-06 and MV-126 are on the page only with
        # the reading beside them (a rule of the page, not a state of the docs).
        for entry in build_dev_log._READING_CATALOG:
            if entry["item"] in ("OOD-04", "OOD-05", "MV-125", "OOD-06", "MV-126"):
                said = f"{', cut-off refit:' if entry['item'] == 'OOD-04' else ','} {entry['limit']};"
                for tail in re.findall(re.escape(entry["bar_reached"]) + r"(?![a-z0-9_])(.{0,60})", page):
                    self.assertTrue(tail.startswith(said), tail)

    def test_live_docs_are_read_only_where_allowed(self) -> None:
        # Guard for D-123 item 6: no other test may read the live docs, so none can pin their state.
        # Finding 3 of the review of PR #1647: the guard catches every way of reaching the live
        # checkout, not one name. It has two halves. Finding 2 of the review of PR #1650: the
        # run-time half also sees a copy being made, a private reader, a linked folder and a
        # child process.
        from scripts import build_dev_log

        # 1) Static: every function of this file that names the live checkout in any form.
        users = _live_root_uses(pathlib.Path(__file__).read_text(encoding="utf-8"))
        self.assertEqual(
            sorted(users),
            [
                "_live_root_uses",  # the names this half looks for
                "_watch_live_root",  # resolves the live root that the recorder compares with
                "_write_fixture_repo",  # copies the catalog's audited records into the pinned state
                "test_backlog_history_git_extraction_and_no_git_fallback",  # git history: shape only
                "test_backlog_history_shallow_clone_fresh_checkout",  # patches the name for the test above
                "test_cli_invocation_writes_site",  # the script's path and working directory
                "test_live_build_holds_what_stays_true_when_main_moves",  # the live invariants
                "test_live_docs_are_read_only_where_allowed",  # this guard
                "test_validate_output_dir_refuses_tracked_repo_paths",  # refuses to write into tracked paths
            ],
        )
        # What the static half sees, on small sources: the name, the builder's own default, a path
        # built from `__file__`, a string that holds a name, and a build or a command line that
        # falls back to the default root. A test that names its root is not counted.
        seen = _live_root_uses(
            "def by_name():\n    return parse(REPO_ROOT)\n"
            "def by_default():\n    return parse(build_dev_log.DEFAULT_REPO_ROOT)\n"
            "def by_import():\n    from scripts.build_dev_log import DEFAULT_REPO_ROOT as root\n    return parse(root)\n"
            "def by_file():\n    return parse(pathlib.Path(__file__).resolve().parent.parent)\n"
            "def by_string():\n    return getattr(build_dev_log, 'DEFAULT_' + 'x') or eval('REPO_ROOT')\n"
            "def by_omission():\n    return build_dev_log.build_dev_log(out_dir=out)\n"
            "def by_command_line():\n    return build_dev_log.main(['--out', str(out)])\n"
            "def on_a_fixture():\n    build_dev_log.main(['--out', str(out), '--repo', str(DOCS)])\n"
            "    return build_dev_log.build_dev_log(repo_root=DOCS, out_dir=out)\n"
        )
        self.assertEqual(
            sorted(seen),
            ["by_command_line", "by_default", "by_file", "by_import", "by_name", "by_omission", "by_string"],
        )

        # 2) Run time: whatever a path is called. Three recorders, and `tearDown` fails the test
        #    that fed one of them. (a) Every function of the builder that takes a path is a docs
        #    reader and is watched, the private ones too; three are left out, each with its reason.
        self.assertEqual(sorted(_UNWATCHED), _docs_readers())
        for name in ("build_dev_log", "parse_audited_readings", "parse_record_index", "_parse_single_reading"):
            self.assertIn(name, _UNWATCHED)
        self.assertEqual(sorted(_NOT_DOCS_READERS), ["_find_git_root", "_sha256", "validate_output_dir"])
        for name in _NOT_DOCS_READERS:
            self.assertTrue(inspect.isfunction(getattr(build_dev_log, name)), f"{name} is not a function of the builder")
            self.assertNotIn(name, _UNWATCHED)
        self.assertEqual(_LIVE_READS, [])

        def seen(action) -> list[str]:
            _LIVE_READS.clear()
            action()
            reads = list(_LIVE_READS)
            _LIVE_READS.clear()
            return reads

        hidden_root = getattr(build_dev_log, "_".join(("DEFAULT", "REPO", "ROOT")))
        catalog = build_dev_log._READING_CATALOG
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            link = tmp_path / "link-to-checkout"
            link.symlink_to(hidden_root, target_is_directory=True)
            relative = tmp_path / os.path.relpath(hidden_root.resolve(), tmp_path.resolve())
            self.assertIn("..", relative.parts)
            # Ways no reading of the source can see: a name put together at run time, a symlink,
            # a relative path, and a build that is given no root at all.
            self.assertIn("parse_row_states", seen(lambda: build_dev_log.parse_row_states(hidden_root)))
            self.assertIn("parse_record_index", seen(lambda: build_dev_log.parse_record_index(link)))
            reads = seen(lambda: build_dev_log.parse_todo_md(relative / "docs" / "todo.md"))
            self.assertEqual(reads, ["parse_todo_md", "open docs/todo.md"])
            build = getattr(build_dev_log, "build_" + "dev_log")
            reads = seen(
                lambda: build(out_dir=tmp_path / "out", template_dir=_resolve_template_dir(tmp_path), built_at=self._STAMP)
            )
            self.assertTrue(
                {"validate_repo_root", "parse_todo_md", "parse_decisions_md", "parse_audited_readings"} <= set(reads)
            )

            # (b) Finding 2 of the review of PR #1650: four reads of the live docs that slipped
            #     the guard. The audit hook sees every file opened and every directory listed
            #     below the live docs by anything in this process, through any name or link.
            # A private reader of the builder, called alone:
            reads = seen(lambda: build_dev_log._parse_single_reading(hidden_root, catalog[0]))
            self.assertEqual(reads, ["_parse_single_reading", f"open {catalog[0]['path']}"])
            # Docs copied out of the live checkout, to be read from the copy. The pinned state is
            # made once, before any test runs; a test that makes one of its own is seen.
            reads = seen(lambda: shutil.copyfile(hidden_root / "docs" / "decisions.md", tmp_path / "decisions-copy.md"))
            self.assertEqual(reads, ["open docs/decisions.md"])
            reads = seen(lambda: _write_fixture_repo(tmp_path / "second-fixture"))
            self.assertEqual(reads, list(dict.fromkeys(f"open {rel}" for entry in catalog for rel in _records_of(entry))))
            reads = seen(lambda: shutil.copytree(hidden_root / "experiments" / "results", tmp_path / "results-copy"))
            self.assertIn("list experiments/results", reads)
            self.assertIn("open experiments/results/G-01.md", reads)
            # A checkout of its own whose `docs/discovery` is a link into the live one: the
            # reader is given a temporary root, and what it lists and opens is the live folder.
            linked = _copy_fixture(tmp_path / "linked")
            shutil.rmtree(linked / "docs" / "discovery")
            (linked / "docs" / "discovery").symlink_to(hidden_root / "docs" / "discovery", target_is_directory=True)
            reads = seen(lambda: build_dev_log.parse_record_index(linked))
            self.assertNotIn("parse_record_index", reads)
            self.assertIn("list docs/discovery", reads)
            self.assertTrue([r for r in reads if r.startswith("open docs/discovery/")], reads)
            last_disc = [e for e in catalog if e["path"].startswith("docs/discovery/")][-1]
            reads = seen(lambda: build_dev_log._parse_single_reading(linked, last_disc))
            self.assertEqual(reads, [f"open {rel}" for rel in _records_of(last_disc)])
            self.assertTrue(last_disc["path"].startswith("docs/discovery/"))

            # (c) A child process is outside both recorders, so its command line is read.
            builder, live, pinned = str(BUILDER_SRC), str(hidden_root), str(DOCS)
            above, below = os.path.split(os.path.realpath(live))
            for argv, cwd, reads_live in (
                ([sys.executable, builder, "--out", "x"], None, True),  # no root given: the script's own checkout
                ([sys.executable, builder, "--repo", live, "--out", "x"], None, True),
                ([sys.executable, builder, f"--repo={link}", "--out", "x"], None, True),
                ([sys.executable, builder, "--repo", ".", "--out", "x"], live, True),
                ([sys.executable, "-m", "scripts.build_dev_log", "--out", "x"], live, True),
                ([sys.executable, builder, "--repo", pinned, "--out", "x"], live, False),
                ([sys.executable, builder, f"--repo={pinned}", "--out", "x"], None, False),
                (["git", "-C", live, "show", "HEAD:docs/todo.md"], None, True),
                (["git", "log", "--format=%H", "--", "docs/todo.md"], live, True),
                (["git", "-C", str(link), "cat-file", "--batch"], None, True),
                (["git", "clone", "-q", f"file://{live}", "x"], None, True),
                (["git", "-C", live, "check-ignore", "-q", "docs"], None, False),  # hands out no content
                (["git", "-C", live, "rev-parse", "--is-shallow-repository"], None, False),
                (["git", "-C", str(tmp_path), "log", "--format=%H"], None, False),
                (["git", "clone", "-q", f"file://{tmp_path}", "x"], live, False),
                (["git", "clone", "-q", live, "x"], str(tmp_path), True),
                (["cat", "docs/todo.md"], live, True),
                (["cat", str(link / "docs" / "decisions.md")], None, True),
                (["tar", "-cf", "x.tar", f"--directory={live}", "docs"], None, True),
                (["cp", "-r", live, "x"], None, True),
                (["cat", str(DOCS / "docs" / "todo.md")], None, False),
                (["cat", "docs/todo.md"], pinned, False),
                ([sys.executable, "-c", "pass"], live, False),  # a working directory alone reads nothing
                # Finding 3 of the review of PR #1656: a command inside a string.
                (["bash", "-c", "cat docs/todo.md"], live, True),
                (["bash", "-lc", "cd docs && cat todo.md"], live, True),
                (["/bin/sh", "-c", "cat docs/todo.md"], live, True),  # what `shell=True` starts
                (["bash", "-c", f"wc -l <{link}/docs/decisions.md"], None, True),
                (["bash", "-c", "git show HEAD:docs/todo.md"], live, True),
                (["bash", "-c", "git log --format=%H"], live, True),
                (["bash", "-c", "python scripts/build_dev_log.py --out x"], live, True),
                (["bash", "-c", f"python scripts/build_dev_log.py --repo={pinned} --out x"], live, False),
                (["bash", "-c", "cat docs/todo.md"], pinned, False),
                (["bash", "-c", "echo done"], live, False),
                ([sys.executable, "-c", "print(open('docs/todo.md').read())"], live, True),
                ([sys.executable, "-c", "import pathlib; pathlib.Path('docs/todo.md').read_text()"], live, True),
                ([sys.executable, "-c", "print(open('docs/todo.md').read())"], pinned, False),
                ([sys.executable, "-c", "from scripts import build_dev_log as b; b.main(['--out', 'x'])"], live, True),
                # Finding 4 of the review of PR #1664: options after the `c`, a program without a
                # blank before it, and a relative path after a change of directory.
                (["bash", "-cx", "cat docs/todo.md"], live, True),
                (["bash", "-c", "-x", "cat docs/todo.md"], live, True),
                (["bash", "-cx", "cat docs/todo.md"], pinned, False),
                ([sys.executable, "-cprint(open('docs/todo.md').read())"], live, True),
                ([sys.executable, "-Icprint(open('docs/todo.md').read())"], live, True),
                ([sys.executable, "-cprint(open('docs/todo.md').read())"], pinned, False),
                (["bash", "-c", f"cd {above} && cat {below}/docs/todo.md"], str(tmp_path), True),
                (["bash", "-c", f"cd {above}; cd {below}/docs; git show HEAD:docs/todo.md"], None, True),
                ([sys.executable, "-c", f"import os; os.chdir('{above}'); open('{below}/docs/todo.md')"], None, True),
                (["bash", "-c", f"cd {above} && echo {below}"], str(tmp_path), True),  # names the checkout
                # Finding 6 of the review of PR #1686: an option before the directory.
                (["bash", "-c", f"cd -- {above} && cat {below}/docs/todo.md"], str(tmp_path), True),
                (["bash", "-c", f"cd -P {above} && cat {below}/docs/todo.md"], str(tmp_path), True),
                (["bash", "-c", f"pushd -n -- {above}; cat {below}/docs/todo.md"], str(tmp_path), True),
                (["bash", "-c", f"cd -P -- {pinned} && cat docs/todo.md"], str(tmp_path), False),
                (["bash", "-c", f"cd {pinned} && cat docs/todo.md"], str(tmp_path), False),
                (["tar", "-cf", "x.tar", "docs"], pinned, False),
            ):
                self.assertEqual(bool(_child_reads_live(argv, cwd)), reads_live, f"{argv} in {cwd}")
            # The hook hands every child of this process to that reading.
            reads = seen(lambda: subprocess.run([sys.executable, builder, "--help"], capture_output=True, check=True))
            self.assertEqual(reads, ["child: the builder on the live checkout"])
            reads = seen(
                lambda: subprocess.run(
                    [sys.executable, "-c", "pass", str(link / "docs" / "todo.md")], capture_output=True, check=True
                )
            )
            self.assertEqual(reads, ["child: docs/todo.md"])
            # The three routes of that finding, run: `os.system`, `bash -c` and `python -c`.
            reads = seen(lambda: os.system(f"cat '{link}/docs/todo.md' > /dev/null"))
            self.assertEqual(reads, ["child: docs/todo.md"])
            self.assertEqual(_command_reads_live("cat docs/todo.md", live), "child: docs/todo.md")
            for argv in (["bash", "-c", "cat docs/todo.md"], [sys.executable, "-c", "open('docs/todo.md').close()"]):
                reads = seen(lambda argv=argv: subprocess.run(argv, cwd=live, capture_output=True, check=True))
                self.assertEqual(reads, ["child: docs/todo.md"], argv)
            self.assertEqual(seen(lambda: os.system("true")), [])

            # A reader given the pinned state or a temporary copy is not recorded, nor is a copy
            # of the pinned state, nor a child that is given the pinned state as its root.
            def on_the_pinned_state() -> None:
                build_dev_log.parse_row_states(DOCS)
                build_dev_log.parse_record_index(_copy_fixture(tmp_path / "copy"))
                build_dev_log._parse_single_reading(DOCS, catalog[0])
                self._build(DOCS, tmp_path / "pinned-out")
                subprocess.run([sys.executable, builder, "--repo", pinned, "--help"], capture_output=True, check=True)

            self.assertEqual(seen(on_the_pinned_state), [])
            # Outside a test the recorders are off: nothing is recorded, whatever is read.
            _WATCH["on"] = False
            build_dev_log.parse_row_states(hidden_root)
            _WATCH["on"] = True
            self.assertEqual(_LIVE_READS, [])
        # Every test but the named ones is held to an empty record by `tearDown`.
        self.assertEqual(
            sorted(_LIVE_ROOT_TESTS),
            [
                "test_backlog_history_git_extraction_and_no_git_fallback",
                "test_live_build_holds_what_stays_true_when_main_moves",
                "test_live_docs_are_read_only_where_allowed",
            ],
        )
        self.assertTrue(set(_LIVE_ROOT_TESTS) <= set(users))

        # The pinned state holds its own moving files (synthetic) and no `.git`.
        self.assertEqual((DOCS / "docs" / "todo.md").read_text(encoding="utf-8"), _FIXTURE_TODO)
        self.assertEqual((DOCS / "docs" / "decisions.md").read_text(encoding="utf-8"), _FIXTURE_DECISIONS)
        for rel, text in _FIXTURE_ROWS.items():
            self.assertEqual((DOCS / rel).read_text(encoding="utf-8"), text)
        self.assertFalse((DOCS / ".git").exists())

    def test_a434_nits_dynamic_stall_parsing_and_no_stale_mv72_fallbacks(self) -> None:
        from scripts import build_dev_log

        # Nit 1: fits_pooled_m and large-model fits parse actual stall counts instead of hardcoding.
        synthetic_pooled = (
            "# MV-99 · D-112 pooled multi-head rehearsal: step 2 execution results\n\n"
            "- **Headline outcome (`results.json['complete'] = true`):**\n"
            "  - fitting **`32` models** (`16` `shared`, `16` `only:role`; **`2` replacements** across all `5` folds; "
            "`0` non-finite models; `0` short cells).\n"
            "  - (**`2` stalls** on `shared` across all `10` heads and **`1` stall** on `only:role`).\n"
        )
        synthetic_large = (
            "# MV-98 · D-112 `3x` pooled `ModernBERT-large` multi-head encoder rehearsal: step 2 execution results\n\n"
            "- **Headline outcome (`results.json['complete'] = true`):**\n"
            "  - fitting **`32` models** (`17` `shared` [`15` base + `2` replacements], `15` `only:role` [`15` base + `0` replacements]; "
            "`0` non-finite models; `0` short cells).\n"
            "- **`results.json['stalled']` counts by arm and head:** `2` across each of the `10` heads on `shared`, `0` on `only:role`.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_repo = pathlib.Path(tmp)
            for fname, body, item, expected_stall in (
                ("docs/discovery/synthetic-pooled.md", synthetic_pooled, "MV-99", "3 stalls"),
                ("docs/discovery/synthetic-large.md", synthetic_large, "MV-98", "2 stalls"),
            ):
                doc_path = tmp_repo / fname
                doc_path.parent.mkdir(parents=True, exist_ok=True)
                doc_path.write_text(body, encoding="utf-8")
                parsed = build_dev_log._parse_single_reading(
                    tmp_repo,
                    {"item": item, "path": fname, "kind": "rehearsal", "scope": f"Synthetic {item}"},
                )
                self.assertIsNotNone(parsed)
                assert parsed is not None
                self.assertIn(expected_stall, parsed["reading"])
                self.assertNotIn("0 stalls", parsed["reading"])

        # Nit 2: _render_north_star_svg fallback endpoints reflect MV-78 (0.65) and MV-84 (0.73 / 0.93).
        svg_fallback = build_dev_log._render_north_star_svg({})
        self.assertIn(">0.65<", svg_fallback)
        self.assertIn(">0.73<", svg_fallback)
        self.assertIn(">0.93<", svg_fallback)
        self.assertNotIn(">0.64<", svg_fallback)
        self.assertNotIn(">0.47<", svg_fallback)
        self.assertNotIn(">0.79<", svg_fallback)

    def test_parse_todo_md_extracts_standing_summary_from_fixture(self) -> None:
        from scripts import build_dev_log

        expected_standing = (
            "**Standing since 2026-12-15 (D-110, D-111 & D-112; part 999, updated round 99):** "
            "Synthetic standing summary tracking MV-63 and IR-03 without live docs/todo.md coupling."
        )
        synthetic_todo = (
            "# Todo\n\n"
            "## Critical path\n\n"
            "**DeepSeek spend on this line (D-094, cap 20 USD, no run starts that could bring it above 18): "
            "1.54 USD**\n\n"
            f"{expected_standing}\n\n"
            "## Recent progress\n\n"
            "- **R313, part 999 (2026-12-15):** Synthetic milestone (#9999, merge `abcdef1`).\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            todo_path = pathlib.Path(tmp) / "todo.md"
            todo_path.write_text(synthetic_todo, encoding="utf-8")
            parsed = build_dev_log.parse_todo_md(todo_path)
            self.assertEqual(parsed["critical_path_standing"], expected_standing)
            self.assertEqual(parsed["latest_part"], 999)

    def test_judges_spend_is_counted_apart_and_never_called_what_it_is_not(self) -> None:
        from scripts import build_dev_log

        line = (
            "**DeepSeek spend on this line (D-094, cap 20 USD, no run starts that could bring it above 18): 1.54 USD**"
            " (`1.54` USD; nothing else)."
        )
        with tempfile.TemporaryDirectory() as tmp:
            todo_path = pathlib.Path(tmp) / "todo.md"

            def judges(rest: str) -> list[str]:
                todo_path.write_text(f"# Todo\n\n{line}{rest}\n\nA later line: the judge cost `9.99` USD.\n", encoding="utf-8")
                parsed = build_dev_log.parse_todo_md(todo_path)
                self.assertEqual(parsed["spend_usd"], "1.54")
                return parsed["judges_usd"]

            apart = " **Counted apart from this cap:** the outside judges of MV-1, `2.50` USD (D-1)"
            self.assertEqual(judges(apart + "."), ["2.50"])
            self.assertEqual(judges(apart + ", and the Claude judge's key, `3.75` of `100` USD (D-2)."), ["2.50", "3.75"])
            self.assertEqual(
                judges(apart + ", and the Claude judge's key, `23.17` of `100` USD (D-147, MV-133 + MV-131 Part 2)."),
                ["2.50", "23.17"],
            )
            self.assertEqual(
                judges(apart + ", and the Claude judge's key, `23.43` of `100` USD (D-147, MV-133 + MV-131 Part 2 + Part 2b)."),
                ["2.50", "23.43"],
            )
            # No such sentence: nothing is claimed, and the title block has no field for it.
            self.assertEqual(judges(""), [])
            page = build_dev_log.render_html(build_dev_log.parse_todo_md(todo_path), [], [])
            self.assertNotIn("Outside judges", page)
            self.assertIn("<dt>DeepSeek</dt><dd>$1.54 / $20.00 USD</dd></div></dl>", page)
            # More than one row may stand behind the panel's amount, and a remark without an amount may follow.
            self.assertEqual(judges(apart.replace("of MV-1,", "of MV-1 and MV-2,") + ". Both are closed."), ["2.50"])
            # Anything else stops the build and names the file and the wanted form.
            key = ", and the Claude judge's key, `3.75` of `100` USD (D-2)."
            head = " **Counted apart from this cap:**"
            for label, rest in (
                # Finding 1 of the review of PR #1687: an amount without "USD" dropped off the page unseen.
                ("no-usd-first", apart.replace("` USD", "`") + key),
                ("no-usd-last", apart + key.replace("` USD", "`")),
                ("no-usd-at-all", apart.replace("` USD", "`") + "."),
                ("other-currency", apart.replace("USD", "EUR") + key),
                ("no-backticks", apart.replace("`2.50`", "2.50") + key),
                # An amount that is not a spend was shown as one.
                ("a-cap", apart + ", and the Claude judge's cap, `100.00` USD (D-2)."),
                ("a-rest", apart + ", and what is left on the Claude judge's key, `77.06` USD (D-2)."),
                ("an-estimate", head + " the estimate for the outside judges of MV-1, `2.50` USD (D-1)."),
                ("a-later-amount", apart + ". The judge's next run may cost `9.00` USD."),
                ("a-later-amount-without-usd", apart + ". The judge's next run may cost `9.00`."),
                # Finding 1 of the review of PR #1693: three more edits that showed or dropped an amount unseen.
                ("a-cap-in-brackets", head + " the outside judges of MV-1, `10.00` USD (the cap, not spent)."),
                ("heading-on-a-line-of-its-own", "\n\n" + apart.strip() + "."),
                ("a-judge-amount-before-the-heading", " A third outside judge cost `9.00` USD." + apart + "."),
                # An amount that is not a judge's, and none that can be read.
                ("not-a-judge", apart + ", and a rented card, `7.00` USD."),
                ("no-amount", head + " the outside judges, little."),
                # A heading in other words removed the field without a word.
                ("other-heading", apart.replace("Counted apart from this cap:", "Not under this cap:")),
                ("colon-outside", apart.replace("cap:**", "cap**:")),
            ):
                with self.subTest(label=label), self.assertRaises(SystemExit) as ctx:
                    judges(rest)
                message = str(ctx.exception)
                self.assertTrue(message.startswith("dev-log: docs/todo.md: wanted "), message)
                self.assertIn("the outside judges of <rows>, `<x.xx>` USD", message)
                self.assertIn("build stops", message)

    def test_md_inline_to_html_renders_nested_code_in_bold_and_italic(self) -> None:
        from scripts import build_dev_log

        self.assertEqual(
            build_dev_log._md_inline_to_html("**`role` held-out kappa**"),
            "<strong><code>role</code> held-out kappa</strong>",
        )
        self.assertEqual(
            build_dev_log._md_inline_to_html("*see `MV-67` & `<tag>`*"),
            "<em>see <code>MV-67</code> &amp; <code>&lt;tag&gt;</code></em>",
        )

    def test_backlog_counts_render_dynamically_from_todo_data(self) -> None:
        from scripts import build_dev_log

        fx_todo = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
        readings = build_dev_log.parse_audited_readings(DOCS)

        mutated_todo = dict(fx_todo)
        mutated_done = fx_todo["done_tasks"] + 41
        mutated_total = fx_todo["total_tasks"] + 55
        mutated_open = mutated_total - mutated_done
        mutated_todo["done_tasks"] = mutated_done
        mutated_todo["total_tasks"] = mutated_total

        html_text = build_dev_log.render_html(
            mutated_todo,
            decisions,
            readings,
        )

        # KPI card reflects mutated done/total/open counts.
        self.assertIn(f'<span class="v">{mutated_done} / {mutated_total}</span>', html_text)
        self.assertIn(f"{mutated_open} open", html_text)
        # SVG legend reflects mutated Total/Open/Done counts.
        self.assertIn(f"Total ({mutated_total})", html_text)
        self.assertIn(f"Open ({mutated_open})", html_text)
        self.assertIn(f"Done ({mutated_done})", html_text)
        # The Figure 2 caption names the source only: the counts are in the legend and the tile.
        self.assertIn('<span class="lbl">Figure 2.</span> docs/todo.md.</figcaption>', html_text)
        self.assertNotIn(" done, ", html_text)
        # Live repo backlog totals do not leak when todo_data is mutated.
        self.assertNotIn(f'Total ({fx_todo["total_tasks"]})', html_text)
        self.assertNotIn(
            f'<span class="v">{fx_todo["done_tasks"]} / {fx_todo["total_tasks"]}</span>',
            html_text,
        )

    def test_a486_r2_table1_rolled_up_cells_wrap_and_unambiguous_label(self) -> None:
        from scripts import build_dev_log

        todo_data = build_dev_log.parse_todo_md(DOCS / "docs" / "todo.md")
        decisions = build_dev_log.parse_decisions_md(DOCS / "docs" / "decisions.md", min_id=100)
        readings = build_dev_log.parse_audited_readings(DOCS)
        html_text = build_dev_log.render_html(
            todo_data,
            decisions,
            readings,
            backlog_history=[{"date": "2026-12-16", "total": 467, "done": 177, "open": 290}],
        )


        tab_m = re.search(
            r'<table id="tab-trajectory">.*?<tbody>(.*?)</tbody></table>',
            html_text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(tab_m, "Missing #tab-trajectory tbody")
        assert tab_m is not None
        rows_html = re.findall(r"<tr>(.*?)</tr>", tab_m.group(1), flags=re.DOTALL)
        rows_by_run: dict[str, list[tuple[str, str]]] = {}
        for row in rows_html:
            cells = re.findall(r"<td([^>]*)>(.*?)</td>", row, flags=re.DOTALL)
            spans = [int(m.group(1)) if (m := re.search(r"colspan=(\d+)", attrs)) else 1 for attrs, _ in cells]
            self.assertEqual(sum(spans), 5, f"Expected 5 columns in #tab-trajectory row: {row}")
            rows_by_run[cells[0][1]] = cells
            # A row without Role and Mark values starts its result in the third column, so a phone
            # shows it without a sideways scroll; no row carries an empty or placeholder cell.
            for attrs, text in cells:
                self.assertNotIn(text.strip(), ("", "-"), f"Empty or placeholder cell in #tab-trajectory row: {row}")
            self.assertIn(spans, ([1, 1, 1, 1, 1], [1, 1, 3]), f"Unexpected cell layout in #tab-trajectory row: {row}")
        for run_label in ("VF-09",):
            self.assertIn(run_label, rows_by_run, f"Missing row {run_label!r}")
            self.assertEqual(len(rows_by_run[run_label]), 3, f"{run_label}: the result spans the three value columns")
            self.assertIn("colspan=3", rows_by_run[run_label][2][0])

        # M1: a Role or Mark cell with several values drops class="n" and separates them by spaces.
        for run_label, cells in rows_by_run.items():
            for attrs, text in cells[2:4] if len(cells) == 5 else ():
                if len(text.split()) > 1:
                    self.assertNotIn('class="n"', attrs, run_label)
                    self.assertNotIn("/", text, run_label)
        for gone in ("MV-67/71/73", "MV-76/80/81", "MV-82"):
            self.assertNotIn(gone, rows_by_run)

        # Single-value numeric Role/Mark cells retain class="n".
        single_value_cells = {
            "MV-78": (2, 3),
            "MV-84": (2, 3),
        }
        for run_label, col_indices in single_value_cells.items():
            self.assertIn(run_label, rows_by_run, f"Missing single-value row {run_label!r}")
            cells = rows_by_run[run_label]
            for idx in col_indices:
                attrs, text = cells[idx]
                self.assertIn(
                    'class="n"',
                    attrs,
                    f"Single-value numeric cell ({run_label}, col {idx}) must retain class=\"n\"",
                )
                self.assertEqual(
                    len(text.split()),
                    1,
                    f"Single-value cell ({run_label}, col {idx}) should contain one value: {text!r}",
                )

    def test_cli_invocation_writes_site(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "cli-out"
            cmd = [
                sys.executable,
                str(BUILDER_SRC),
                "--repo",
                str(DOCS),
                "--out",
                str(out_dir),
                "--template-dir",
                str(tpl_dir),
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"CLI failed: {proc.stderr}\n{proc.stdout}")
            self.assertTrue((out_dir / "index.html").is_file())
            self.assertTrue((out_dir / "report.css").is_file())
            self.assertTrue((out_dir / "report.js").is_file())

            # The last line of the build states when the log was built and what it covers last.
            last_line = proc.stdout.strip().splitlines()[-1]
            line_m = re.fullmatch(
                r"dev-log built (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) covers-through (((?:BM|MV|OOD|D|LY|IR|VF)-\d+)(?: Part \d+[a-z]?)?|G-\d+ passed)",
                last_line,
            )
            self.assertIsNotNone(line_m, f"Unexpected last line of the build: {last_line!r}")
            assert line_m is not None
            build_info = json.loads((out_dir / "build.json").read_text(encoding="utf-8"))
            self.assertEqual(build_info, {"built_utc": line_m.group(1), "covers_through": line_m.group(2)})

    def test_d191_burning_mode_gate_runners_and_distillation_wiring(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "d191")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("D-191", readings)
            tldr = readings["D-191"]["tldr"]
            for token in (
                "burning mode",
                "≤10%",
                "10–30%",
                ">30%",
                "0.50",
                "G-01",
                "D-192",
                "50-flag",
                "0.1987",
                "1.7067",
                "18.9955",
                "17.29",
                "2208.62",
                "G-03.6",
                "20-flag",
                "read-answers",
                "DS-03/DS-04",
                "LY-01/PT-05",
                "1540.03",
                "35.65",
                "6.52",
                "no gate pass",
                "I6",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in D-191 TL;DR")
            for pr_tok in ("PR #1793", "PR #1794", "PR #1795", "PR #1796", "PR #1797", "PR #1799", "PR #1800", "PR #1801"):
                self.assertIn(pr_tok, readings["D-191"]["reading"], f"missing {pr_tok!r} in D-191 reading")
                self.assertNotIn(pr_tok, tldr, f"vanity PR number {pr_tok!r} must not appear in main view")

            # Strict fail-closed: mutating or dropping required lines stops the build and names the file.
            for label, rel, old, new in (
                ("missing-d191", "docs/decisions.md", "## D-191 —", "## D-999 —"),
                ("missing-d192", "docs/decisions.md", "## D-192 —", "## D-998 —"),
                ("bad-g03-vram", "docs/todo-01-experiments.md", "peak VRAM `2208.62 MB`", "peak VRAM `bad`"),
                ("bad-g04-pr", "docs/todo-01-experiments.md", "PR #1793", "PR #0000"),
                ("bad-g05-compat", "docs/todo-01-experiments.md", "PR #1801", "PR #0000"),
                ("bad-pt05-vram", "docs/todo-04-analysis.md", "`peak_vram_mb = 1540.03 MB`", "`peak_vram_mb = bad`"),
                ("bad-ds03-pr", "docs/todo-04-analysis.md", "PR #1795", "PR #0000"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

    def test_d193_g03_passed_verdict_basis_and_limits(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "d193")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("D-193", readings)
            tldr = readings["D-193"]["tldr"]
            for token in (
                "1/12",
                "BAAI/bge-m3",
                "1024-dim",
                "128-dim PCA",
                "EX-01",
                "0.1987",
                "1.7067",
                "18.9955",
                "17.29",
                "2208.62",
                "crowd-labelled",
                "LLM-built",
                "synthetic",
                "G-04.5",
                "G-05.3",
                "G-01 provisional",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in D-193 TL;DR")
            self.assertIn("PR #1803", readings["D-193"]["reading"])
            self.assertNotIn("PR #1803", tldr, "vanity PR number must not appear in main view")
            self.assertNotIn("no gate pass", tldr)

            # With G-03 marked passed in docs/todo.md: 1/12 gates passed and Gates KPI names G-03.
            passed_repo = _copy_fixture(tmp_path / "repo-g03-passed")
            self._mutate(
                passed_repo,
                "docs/todo.md",
                (("| G-03 | Embedding model | model default | ☐ |", "| G-03 | Embedding model | model default | ☑ passed (D-193) |"),),
            )
            _res_p, page_p = self._build(passed_repo, tmp_path / "out-g03-passed")
            self.assertIn("<strong>Next:</strong> 1/12 gates read passed.", page_p)
            self.assertIn('<span class="l">Gates</span><span class="v">1 / 12</span>G-03 passed; G-01 prov.', page_p)

            # Strict fail-closed: mutating required lines in G-03.md, D-193 or G-03.6 stops the build.
            for label, rel, old, new in (
                ("missing-d193", "docs/decisions.md", "## D-193 —", "## D-997 —"),
                ("bad-g03-verdict", "experiments/results/G-03.md", "> **Status:** `passed` (`D-193`", "> **Status:** `failed` (`D-193`"),
                ("bad-g03-warm", "experiments/results/G-03.md", "warm median `0.1987 s/1k words`", "warm median `bad s/1k words`"),
                ("bad-g03-6-pr", "docs/todo-01-experiments.md", "PR #1803", "PR #0000"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

    def test_d194_g04_passed_d195_g05_parked_and_d196_gq_rules(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "d194")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12400)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("D-194", readings)
            tldr = build_dev_log._tldr_sentence(readings["D-194"])
            for token in (
                "D-194",
                "G-04",
                "2/12",
                "0.2107",
                "0.0645",
                "0.7302",
                "1.7188",
                "0.5408",
                "0.0178–0.0681",
                "0.0988",
                "0.50",
                "0.0236",
                "0.9635",
                "5.5625",
                "G-04.5",
                "RD-02 retired",
                "G-05 parked",
                "D-195",
                "DS-03/DS-04/PT-01–PT-05",
                "LY-01–LY-08",
                "D-192",
                "D-196",
                "no-lease unload",
                "0/6 live signal flags",
                "I6",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in D-194 TL;DR")
            self.assertIn("PR #1811", readings["D-194"]["reading"])
            self.assertNotIn("PR #1811", tldr, "vanity PR number must not appear in main view")

            # With G-03 and G-04 marked passed in docs/todo.md: 2/12 gates passed and Gates KPI names G-03, G-04.
            passed_repo = _copy_fixture(tmp_path / "repo-g04-passed")
            self._mutate(
                passed_repo,
                "docs/todo.md",
                (
                    ("| G-03 | Embedding model | model default | ☐ |", "| G-03 | Embedding model | model default | ☑ passed (D-193) |"),
                    ("| G-04 | Fast layer | live results | ☐ |", "| G-04 | Fast layer | live results | ☑ passed (D-194) |"),
                ),
            )
            _res_p, page_p = self._build(passed_repo, tmp_path / "out-g04-passed")
            self.assertIn("<strong>Next:</strong> 2/12 gates read passed.", page_p)
            self.assertIn('<span class="l">Gates</span><span class="v">2 / 12</span>G-03, G-04 passed; G-01 prov.', page_p)

            # Strict fail-closed: mutating required lines in G-04.md, D-194..D-196, or G-04.6 stops the build.
            for label, rel, old, new in (
                ("missing-d194", "docs/decisions.md", "## D-194 —", "## D-996 —"),
                ("missing-d195", "docs/decisions.md", "## D-195 —", "## D-995 —"),
                ("missing-d196", "docs/decisions.md", "## D-196 —", "## D-994 —"),
                ("bad-g04-verdict", "experiments/results/G-04.md", "> **Status:** `passed` (`D-194`", "> **Status:** `failed` (`D-194`"),
                ("bad-g04-tau", "experiments/results/G-04.md", "`tau = 0.7302`", "`tau = bad`"),
                ("bad-g04-6-pr", "docs/todo-01-experiments.md", "PR #1811", "PR #0000"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

    def test_d198_live_distillation_two_layer_and_d197_d198_rulings(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "d198")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12400)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("D-198", readings)
            tldr = build_dev_log._tldr_sentence(readings["D-198"])
            for token in (
                "D-198",
                "40 public OOD docs",
                "7,581s",
                "LLM-built provisional",
                "$0.00",
                "DS-03/DS-04/PT-05",
                "0.4369",
                "0.3659",
                "0.35/0.39 ms",
                "-0.0132",
                "PT-03",
                "+0.0149",
                "+0.0020",
                "EX-01/EX-02",
                "128d",
                "91 buckets",
                "8.0x",
                "2.71x",
                "19.62",
                "53.20",
                "0 leaks",
                "LY-01",
                "TwoLayerAnalysisHandler",
                "BAAI/bge-m3",
                "RD-01/D-194",
                "editor/demo/",
                "#paired-signals-panel",
                "61.79/69.72 ms",
                "synthetic",
                "D-197",
                "D-192 P1",
                "non-directive",
                "paired segments together",
                "d192-consistency-r313-v2",
                "G-04 redundancy opt-in",
                "G-01 move off (I6)",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in D-198 TL;DR")
            for pr_tok in ("PR #1813", "PR #1820", "PR #1824", "PR #1828"):
                self.assertIn(pr_tok, readings["D-198"]["reading"], f"missing {pr_tok!r} in D-198 reading")
                self.assertNotIn(pr_tok, tldr, f"vanity PR number {pr_tok!r} must not appear in main view")

            # Strict fail-closed: mutating required lines in D-197/D-198, discovery docs, or LY-01 stops the build.
            for label, rel, old, new in (
                ("missing-d197", "docs/decisions.md", "## D-197 —", "## D-993 —"),
                ("missing-d198", "docs/decisions.md", "## D-198 —", "## D-992 —"),
                ("bad-ds03-f1", "docs/discovery/ds03-live-distillation-r313.md", "`0.436865`", "`bad`"),
                ("bad-pt03-delta", "docs/discovery/pt03-context-features-ablation-r313.md", "`+0.014943`", "`bad`"),
                ("bad-ex01-p95", "docs/discovery/ex01-live-exemplar-index-r313.md", "`19.6150`", "`bad`"),
                ("bad-ly01-p95", "docs/discovery/ly01-live-onnx-service-bench-r313.md", "`69.7156`", "`bad`"),
                ("bad-ly01-pr1828", "docs/todo-04-analysis.md", "PR #1828", "PR #0000"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

    def test_d199_paired_layout_and_d192_live_stack(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "d199")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12400)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("D-199", readings)
            tldr = build_dev_log._tldr_sentence(readings["D-199"])
            for token in (
                "D-199",
                "supersedes D-198 bubble-quote layout",
                "side-by-side full-segment",
                "in-place highlights",
                "/work/reviewserver/templates/",
                "no fork",
                "d192-consistency-r313-v3",
                "5-layer retrieval stack",
                "63.76/88.73 ms",
                "source-coverage 4.95×→2.62 ms",
                "gemma-26b-gguf",
                "160/160",
                "public OOD paraphrases",
                "0.9971",
                "0.9783",
                "0.9934",
                "0.9655",
                "--enable-nli default-OFF",
                "batch size 32",
                "23.62×",
                "3323.28→140.71 ms",
                "146.11 ms",
                "3082.38 MiB",
                "17-signal parity",
                "50.95×/32.80×",
                "0.4369→0.4787",
                "0.33 ms",
                "40 public OOD",
                "7,581 sents",
                "7/8 MLP adopted",
                "own-conclusion",
                "0.0339→0.5138",
                "0.2894→0.5666",
                "1.83/2.14 ms",
                "<5.0 ms PASSED",
                "LLM-built provisional",
                "synthetic provisional",
                "0 expert",
                "$0.00",
                "G-01 move off (I6)",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in D-199 TL;DR")
            for banned in ("filler", "fluff", "cuttable", "trim"):
                self.assertNotIn(banned, readings["D-199"]["tldr"].lower())
                self.assertNotIn(banned, readings["D-199"]["row"].lower())
            for pr_tok in ("PR #1831", "PR #1833", "PR #1834"):
                self.assertIn(pr_tok, readings["D-199"]["reading"], f"missing {pr_tok!r} in D-199 reading")
                self.assertNotIn(pr_tok, tldr, f"vanity PR number {pr_tok!r} must not appear in main view")

            # Strict fail-closed: mutating required lines in D-199, discovery docs, or LY-01 stops the build.
            for label, rel, old, new in (
                ("missing-d199", "docs/decisions.md", "## D-199 —", "## D-991 —"),
                ("bad-d199-template", "docs/decisions.md", "d192-consistency-r313-v3", "d192-consistency-r313-bad"),
                ("bad-ly01-5l-e2e", "docs/discovery/ly01-d192-live-bench-r313.md", "`63.7587`", "`bad`"),
                ("bad-ly01-sc-vec", "docs/discovery/ly01-d192-live-bench-r313.md", "`2.6200`", "`bad`"),
                ("bad-ly01-nli-batched", "docs/discovery/ly01-d192-live-bench-r313.md", "`140.7124`", "`bad`"),
                ("bad-ly01-nli-vram", "docs/discovery/ly01-d192-live-bench-r313.md", "**`3082.38 MiB`**", "**`bad MiB`**"),
                ("bad-sc-para-auc", "docs/discovery/d192-source-coverage-validation-r313.md", "| 0.9999 | 0.9971 |", "| 0.9999 | bad |"),
                ("bad-sc-para-sd-f1", "docs/discovery/d192-source-coverage-validation-r313.md", "| 0.9686 | 0.9625 | 0.9655 |", "| 0.9686 | 0.9625 | bad |"),
                ("bad-ds03-vec-f1", "docs/discovery/ds03-live-distillation-r313.md", "`0.478686`", "`bad`"),
                ("bad-ds03-vec-speedup", "docs/discovery/ds03-live-distillation-r313.md", "**`50.95x`**", "**`badx`**"),
                ("bad-ds03-8mark-med", "docs/discovery/ds03-live-mark-distillation-r313.md", "| `2.4498` | `1.8274` |", "| `2.4498` | `bad` |"),
                ("bad-ds03-8mark-hedged", "docs/discovery/ds03-live-mark-distillation-r313.md", "0.4710·0.5652·0.5138", "0.4710·0.5652·bad"),
                ("bad-ly01-pr1831", "docs/todo-04-analysis.md", "PR #1831", "PR #0000"),
                ("bad-ly01-pr1833", "docs/todo-04-analysis.md", "PR #1833", "PR #0000"),
                ("bad-ly01-pr1834", "docs/todo-04-analysis.md", "PR #1834", "PR #0000"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

    def test_d200_d203_refresh_and_live_stack(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "d203")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12400)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("D-203", readings)
            tldr = build_dev_log._tldr_sentence(readings["D-203"])
            for token in (
                "D-203",
                "16.59×–24.66×",
                "26.64→1.61 ms",
                "65.50→3.04 ms",
                "138.73→5.63 ms",
                "53.18/97.74 ms",
                "synthetic provisional",
                "D-200",
                "<=3",
                "Stage-1 UI",
                "todo-05/todo-06",
                "d192-consistency-r313-v3",
                "30 OOD pairs/22d",
                "diff-review/1",
                "1440×900/390×844",
                "D-201/D-202",
                "ModernBERT-large",
                "9-head",
                "arXiv+Gutenberg",
                "2026-12-28",
                "no auto-push",
                "48/48",
                "0.5326",
                "0.5320",
                ">=0.55",
                "Gemma fallback",
                "gemma-26b+qwen3.8-27b-hq+NOTICE",
                "embed-write-demo",
                "CC BY 4.0",
                "42s/40 scored",
                "tau 0.7302",
                "T 1.7188",
                "0 private hits",
                "D-197/I8",
                "LLM-built provisional",
                "LLM-built public-OOD provisional",
                "0 expert",
                "$0.00",
                "G-01 move off (I6)",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in D-203 TL;DR")
            for banned in ("filler", "fluff", "cuttable", "trim"):
                self.assertNotIn(banned, readings["D-203"]["tldr"].lower())
                self.assertNotIn(banned, readings["D-203"]["row"].lower())
            self.assertIn("PR #1877", readings["D-203"]["reading"])
            self.assertNotIn("PR #1877", tldr, "vanity PR number must not appear in main view")

            # Deterministic build & template checksum integrity.
            res2, page2 = self._build(DOCS, tmp_path / "d203-repeat")
            self.assertEqual(page, page2)
            self.assertEqual(res["index_sha256"], res2["index_sha256"])
            self.assertEqual(res["report_css_sha256"], res2["report_css_sha256"])
            self.assertEqual(res["report_js_sha256"], res2["report_js_sha256"])

            # Strict fail-closed: mutating required lines in D-200..D-203 or discovery docs stops the build.
            for label, rel, old, new in (
                ("missing-d200", "docs/decisions.md", "## D-200 —", "## D-900 —"),
                ("missing-d201", "docs/decisions.md", "## D-201 —", "## D-901 —"),
                ("missing-d202", "docs/decisions.md", "## D-202 —", "## D-902 —"),
                ("missing-d203", "docs/decisions.md", "## D-203 —", "## D-903 —"),
                ("bad-ly01-a792-30s", "docs/discovery/ly01-d192-live-bench-r313.md", "`97.7375`", "`bad`"),
                ("bad-ly01-a792-marks12", "docs/discovery/ly01-d192-live-bench-r313.md", "`1.6058`", "`bad`"),
                ("bad-v3-pairs", "docs/discovery/d199-consistency-diff-review-v3-r313.md", "`30` across `22`", "`bad` across `22`"),
                ("bad-d202-kmin", "docs/discovery/d202-apache2-teacher-screen-r313.md", "**0.5326**", "**bad**"),
                ("bad-d202-kgra", "docs/discovery/d202-apache2-teacher-screen-r313.md", "**0.5320**", "**bad**"),
                ("bad-d203-scored", "docs/discovery/d203-scroll-folding-showcase-r313.md", "`42` sentences total (`40` evaluated", "`42` sentences total (`bad` evaluated"),
                ("bad-d203-tau", "docs/discovery/d203-scroll-folding-showcase-r313.md", "`tau = 0.7302`", "`tau = bad`"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

    def test_d204_d208_refresh_public_hf_and_wave1(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "d208")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12400)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("D-208", readings)
            tldr = build_dev_log._tldr_sentence(readings["D-208"])
            for token in (
                "D-204–D-208",
                "D-208",
                "gemma-26b+qwen3.8-27b-hq",
                "5,664s/80",
                "0.6505",
                "gpt-oss-120b",
                "4 dual-3090",
                "Gemma fallback",
                "ModernBERT-large 9-head",
                "40-doc public-ood-eval/3,360s",
                "0.7946",
                "0.8087",
                "0.0183",
                "56.90%",
                "4.08%",
                "0.6996",
                "no auto-push",
                "100.00%",
                "1,567s",
                "69.75%",
                "33.51/42.69 ms",
                "822 MB",
                "embed-write-demo",
                "CC BY 4.0",
                "163s/6p",
                "0 prose",
                "0 px reflow",
                "Legend",
                "D-197/I8",
                "1440×900/390×844",
                "74.42 ms/92.23 ms/99.45 ms",
                "2,978.24 MB",
                "0.0934 ms",
                "stw.signal/v2",
                "service/server.py",
                "DE-06",
                "D-199 paired context",
                "4/4",
                "LLM-built public-only provisional",
                "LLM-built provisional",
                "synthetic/public-OOD provisional",
                "0 expert",
                "$0.00",
                "G-01 move off (I6)",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in D-208 TL;DR")
            for banned in ("filler", "fluff", "cuttable", "trim"):
                self.assertNotIn(banned, readings["D-208"]["tldr"].lower())
                self.assertNotIn(banned, readings["D-208"]["row"].lower())
            self.assertNotIn("PR #", tldr, "vanity PR number must not appear in main view")

            # Deterministic build & template checksum integrity.
            res2, page2 = self._build(DOCS, tmp_path / "d208-repeat")
            self.assertEqual(page, page2)
            self.assertEqual(res["index_sha256"], res2["index_sha256"])
            self.assertEqual(res["report_css_sha256"], res2["report_css_sha256"])
            self.assertEqual(res["report_js_sha256"], res2["report_js_sha256"])

            # Strict fail-closed: mutating required lines in D-204..D-208 or discovery/result files stops the build.
            for label, rel, old, new in (
                ("missing-d204", "docs/decisions.md", "## D-204 —", "## D-904 —"),
                ("missing-d205", "docs/decisions.md", "## D-205 —", "## D-905 —"),
                ("missing-d206", "docs/decisions.md", "## D-206 —", "## D-906 —"),
                ("missing-d207", "docs/decisions.md", "## D-207 —", "## D-907 —"),
                ("missing-d208", "docs/decisions.md", "## D-208 —", "## D-908 —"),
                ("bad-d201-kappa", "docs/discovery/d201-public-dual-teacher-label-r313.md", "`0.650521`", "`bad`"),
                ("bad-d204-verdict", "docs/discovery/d204-gpt-oss-teacher-screen-r313.md", "`gemma_fallback`", "`unknown`"),
                ("bad-d206-kappa", "docs/discovery/d206-public-modernbert-train-eval-r313.md", "**Role κ = `0.7946`**", "**Role κ = `bad`**"),
                ("bad-d206-hf-onnx", "docs/discovery/d206-hf-package-verification-r313.md", "**`100.00%` top-1 role parity**", "**`bad%` top-1 role parity**"),
                ("bad-d205-ccby", "docs/discovery/d205-pdf-overlay-showcase-r313.md", "CC BY 4.0", "NO LICENSE"),
                ("bad-d208-json-pass", "experiments/results/D-208-demo-legend-browser.json", '"all_passed": true', '"all_passed": false'),
                ("bad-d208-json-sents", "experiments/results/D-208-demo-legend-browser.json", '"total_sentences": 163', '"total_sentences": "bad"'),
                ("bad-ir04-w1-p50", "experiments/results/IR-04-fast-path-100k-latency.md", "| 74.42 | 92.23 |", "| bad | 92.23 |"),
                ("bad-adv2-contract", "docs/discovery/d206-advisory-run2-r313.md", "stw.signal/v2", "stw.signal/bad"),
                ("bad-de06-json-pass", "experiments/results/DE-06-live-paired-context-browser.json", '"all_passed": true', '"all_passed": false'),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

    def test_d209_d210_refresh_a2000_bench_and_stage1_closures(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "d210")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12400)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("D-210", readings)
            tldr = build_dev_log._tldr_sentence(readings["D-210"])

            # Compute expected active checkbox ratio dynamically from the fixture's docs/todo-0*.md.
            fx_done = 0
            fx_open = 0
            for todo_file in sorted((DOCS / "docs").glob("todo-0*.md")):
                txt = todo_file.read_text(encoding="utf-8")
                fx_done += len(re.findall(r"^- \[[xX]\] ", txt, re.M))
                fx_open += len(re.findall(r"^- \[ \] ", txt, re.M))
            fx_ratio = f"{fx_done}/{fx_done + fx_open}"

            for token in (
                "D-209–D-210",
                "D-209",
                "A2000",
                "NVIDIA RTX A2000 12GB",
                "gpu.a2000:6GB",
                "4,771.54",
                "5,248.00",
                "5,500",
                "31.45–32.24",
                "0 errors",
                "D-210",
                "Stage-1 Workbench",
                f"closes initial 9 wired rows (ED-04, ED-05, AP-03, AP-04, AP-05, OV-01, OV-04, IN-01, LY-01); active docs/todo-0*.md now {fx_ratio}",
                "ED-04",
                "ED-05",
                "AP-03",
                "AP-04",
                "AP-05",
                "OV-01",
                "OV-04",
                "IN-01",
                "LY-01",
                "LLM-built / public-OOD provisional",
                "0 expert",
                "$0.00",
                "offline I9",
                "not a gate verdict",
                "G-01 move off (I6)",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in D-210 TL;DR")
            self.assertIn("expert_count = 0", page)
            for banned in ("filler", "fluff", "cuttable", "trim"):
                self.assertNotIn(banned, readings["D-210"]["tldr"].lower())
                self.assertNotIn(banned, readings["D-210"]["row"].lower())
            self.assertNotIn("PR #", tldr, "vanity PR number must not appear in main view")

            # Dynamic checkbox counting: constructing 425 [x] and 221 [ ] rows renders 425/646 (never hard-coded).
            repo_425 = _copy_fixture(tmp_path / "repo-425")
            extra_done = 425 - fx_done
            extra_open = 221 - fx_open
            self.assertGreaterEqual(extra_done, 0)
            self.assertGreaterEqual(extra_open, 0)
            todo02_425 = repo_425 / "docs" / "todo-02-embedding.md"
            todo02_425_existing = todo02_425.read_text(encoding="utf-8") if todo02_425.exists() else "# Embedding (fixture)\n\n"
            pad_lines = [f"- [x] **SYN-D{i}** `[A]` Done.\n" for i in range(extra_done)] + [
                f"- [ ] **SYN-O{i}** `[A]` Open.\n" for i in range(extra_open)
            ]
            todo02_425.write_text(todo02_425_existing + "".join(pad_lines), encoding="utf-8")
            _res_425, page_425 = self._build(repo_425, tmp_path / "out-425")
            readings_425 = {r["item"]: r for r in build_dev_log.parse_audited_readings(repo_425, strict=True)}
            self.assertIn("425/646", readings_425["D-210"]["tldr"])
            self.assertIn("425/646", readings_425["D-210"]["row"])
            self.assertIn("425/646", html.unescape(self._paragraph(page_425, "Newest results")))

            # Deterministic build & template checksum integrity.
            res2, page2 = self._build(DOCS, tmp_path / "d210-repeat")
            self.assertEqual(page, page2)
            self.assertEqual(res["index_sha256"], res2["index_sha256"])
            self.assertEqual(res["report_css_sha256"], res2["report_css_sha256"])
            self.assertEqual(res["report_js_sha256"], res2["report_js_sha256"])

            # Fresh checkout fallback (no output/, no .git commondir): parses tracked LY-01 record in docs/todo-04-analysis.md fail-closed.
            json_rel = "output/ly01-modernbert-nli-bench-r313/d209_a2000_profile_summary.json"
            repo_fresh = _copy_fixture(tmp_path / "repo-fresh-checkout")
            shutil.rmtree(repo_fresh / "output")
            self.assertFalse((repo_fresh / "output").exists())
            self.assertFalse((repo_fresh / ".git").exists())
            res_fresh, page_fresh = self._build(repo_fresh, tmp_path / "out-fresh-checkout")
            build_dev_log.check_privacy(page_fresh)
            counts_fresh = _page_counts(page_fresh)
            self.assertLessEqual(counts_fresh["bytes"], 12400)
            self.assertLessEqual(counts_fresh["words"], 1200)
            self.assertLessEqual(counts_fresh["prose"], 500)
            self.assertEqual(res_fresh["covers_through"], "VF-09")
            readings_fresh = {r["item"]: r for r in build_dev_log.parse_audited_readings(repo_fresh, strict=True)}
            tldr_fresh = build_dev_log._tldr_sentence(readings_fresh["D-210"])
            for token in (
                "D-209–D-210",
                "RTX A2000",
                "gpu.a2000:6GB",
                "4,771.54",
                "5,248.00",
                "6 GB budget",
                "31.45–32.24",
                "0 errors",
                "LLM-built / public-OOD provisional",
                "0 expert",
                "$0.00",
                "offline I9",
                "not a gate verdict",
                f"closes initial 9 wired rows (ED-04, ED-05, AP-03, AP-04, AP-05, OV-01, OV-04, IN-01, LY-01); active docs/todo-0*.md now {fx_ratio}",
            ):
                self.assertIn(token, tldr_fresh, f"missing {token!r} in fresh-checkout D-210 TL;DR")

            # Fail-closed in fresh checkout when tracked LY-01 figures or invariants are missing/malformed.
            for label, old, new in (
                ("fresh-bad-vram-budget", "`within_vram_budget=true`", "`within_vram_budget=false`"),
                ("fresh-bad-invariants", "`all_invariants_clean=true`", "`all_invariants_clean=false`"),
                ("fresh-bad-errors", "`total_errors=0`", "`total_errors=1`"),
                ("fresh-bad-alloc", "`4,771.54 MiB`", "`bad MiB`"),
                ("fresh-bad-expert", "`expert_count = 0`", "`expert_count = 1`"),
            ):
                with self.subTest(strict=label):
                    repo_fb = _copy_fixture(tmp_path / f"repo-{label}")
                    shutil.rmtree(repo_fb / "output")
                    self._mutate(repo_fb, "docs/todo-04-analysis.md", ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo_fb, tmp_path / f"out-{label}")
                    self.assertIn("docs/todo-04-analysis.md", str(ctx.exception))

            # Strict fail-closed: invalid d209_a2000_profile_summary.json (when present), missing D-209/D-210, or unchecked Stage-1 row stops the build.

            for label, field, bad_val in (
                ("bad-vram-budget", "within_vram_budget", False),
                ("bad-invariants", "all_invariants_clean", False),
                ("bad-total-errors", "total_errors", 1),
                ("bad-expert-count", "expert_count", 1),
                ("bad-offline", "offline", False),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    payload = json.loads((repo / json_rel).read_text(encoding="utf-8"))
                    payload[field] = bad_val
                    (repo / json_rel).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn("d209_a2000_profile_summary.json", str(ctx.exception))

            for label, rel, old, new in (
                ("missing-d209", "docs/decisions.md", "## D-209 —", "## D-909 —"),
                ("missing-d210", "docs/decisions.md", "## D-210 —", "## D-910 —"),
                ("unchecked-ly01", "docs/todo-04-analysis.md", "- [x] **LY-01**", "- [ ] **LY-01**"),
                ("unchecked-ov01", "docs/todo-05-visualization.md", "- [x] **OV-01**", "- [ ] **OV-01**"),
                ("unchecked-ed04", "docs/todo-06-editor.md", "- [x] **ED-04**", "- [ ] **ED-04**"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn("dev-log:", str(ctx.exception))

    def test_ly08_stage1_workbench_dev_log_refresh(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "ly08")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12400)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("LY-08", readings)
            tldr = build_dev_log._tldr_sentence(readings["LY-08"])

            # Compute expected active checkbox ratio dynamically from the fixture's docs/todo-0*.md.
            fx_done = 0
            fx_open = 0
            for todo_file in sorted((DOCS / "docs").glob("todo-0*.md")):
                txt = todo_file.read_text(encoding="utf-8")
                fx_done += len(re.findall(r"^- \[[xX]\] ", txt, re.M))
                fx_open += len(re.findall(r"^- \[ \] ", txt, re.M))
            fx_ratio = f"{fx_done}/{fx_done + fx_open}"

            for token in (
                "Stage-1 Workbench",
                "LY-08",
                "UX-05",
                "AP-02",
                "IA-05",
                "IN-05",
                "LG-03–LG-05",
                "BH-05",
                "RE-03",
                "OV-02",
                "IN-02–IN-04",
                "DisagreementMonitor",
                f"active docs/todo-0*.md now {fx_ratio}",
                "4/4",
                "1440x900",
                "390x844",
                "light/dark",
                "0 errors",
                "0 px overflow",
                "LLM-built / synthetic browser verification (provisional)",
                "0 expert",
                "$0.00",
                "offline I9",
                "not a gate verdict",
                "G-01 move off (I6)",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in LY-08 TL;DR")
            self.assertIn("expert_count = 0", page)
            for banned in ("filler", "fluff", "cuttable", "trim"):
                self.assertNotIn(banned, readings["LY-08"]["tldr"].lower())
                self.assertNotIn(banned, readings["LY-08"]["row"].lower())
            self.assertNotIn("PR #", tldr, "vanity PR number must not appear in main view")

            # Dynamic checkbox counting: constructing 462 [x] and 184 [ ] rows renders 462/646 (never hard-coded).
            repo_462 = _copy_fixture(tmp_path / "repo-462")
            extra_done = 462 - fx_done
            extra_open = 184 - fx_open
            self.assertGreaterEqual(extra_done, 0)
            self.assertGreaterEqual(extra_open, 0)
            todo02_462 = repo_462 / "docs" / "todo-02-embedding.md"
            todo02_462_existing = todo02_462.read_text(encoding="utf-8") if todo02_462.exists() else "# Embedding (fixture)\n\n"
            pad_lines = [f"- [x] **SYN-D{i}** `[A]` Done.\n" for i in range(extra_done)] + [
                f"- [ ] **SYN-O{i}** `[A]` Open.\n" for i in range(extra_open)
            ]
            todo02_462.write_text(todo02_462_existing + "".join(pad_lines), encoding="utf-8")
            readings_462 = {r["item"]: r for r in build_dev_log.parse_audited_readings(repo_462, strict=True)}
            self.assertIn("462/646", readings_462["LY-08"]["tldr"])
            self.assertIn("462/646", readings_462["LY-08"]["row"])

            # Fail-closed when either browser JSON artifact is missing.
            ly08_rel = "experiments/results/LY-08-live-debug-panel-browser.json"
            ux05_rel = "experiments/results/UX-05-live-acceptance-stats-browser.json"
            for label, rel in (("missing-ly08-json", ly08_rel), ("missing-ux05-json", ux05_rel)):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    (repo / rel).unlink()
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

            # Fail-closed when either browser JSON has all_passed != true, expert_count != 0, or bad provenance/case.
            for label, rel, mutator in (
                ("ly08-all-passed-false", ly08_rel, lambda d: d.__setitem__("all_passed", False)),
                ("ly08-expert-nonzero", ly08_rel, lambda d: d.__setitem__("expert_count", 1)),
                ("ly08-bad-provenance", ly08_rel, lambda d: d.__setitem__("provenance", "expert")),
                ("ly08-case-overflow", ly08_rel, lambda d: d["cases"][0].__setitem__("horizontal_overflow_px", 4)),
                ("ly08-case-i8-dirty", ly08_rel, lambda d: d["cases"][0].__setitem__("i8_clean", False)),
                ("ux05-all-passed-false", ux05_rel, lambda d: d.__setitem__("all_passed", False)),
                ("ux05-expert-nonzero", ux05_rel, lambda d: d.__setitem__("expert_count", 2)),
                ("ux05-cases-mismatch", ux05_rel, lambda d: d.__setitem__("cases_passed", 3)),
                ("ux05-case-errors", ux05_rel, lambda d: d["cases"][1].__setitem__("console_or_page_errors_count", 1)),
                ("ux05-case-i9-dirty", ux05_rel, lambda d: d["cases"][1].__setitem__("i9_clean", False)),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    payload = json.loads((repo / rel).read_text(encoding="utf-8"))
                    mutator(payload)
                    (repo / rel).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

            # Fail-closed when any newly closed Stage-1 row is unchecked in docs/todo-0*.md.
            for label, rel, old, new in (
                ("unchecked-ly08", "docs/todo-04-analysis.md", "- [x] **LY-08**", "- [ ] **LY-08**"),
                ("unchecked-ux05", "docs/todo-07-proposals.md", "- [x] **UX-05**", "- [ ] **UX-05**"),
                ("unchecked-ap02", "docs/todo-06-editor.md", "- [x] **AP-02**", "- [ ] **AP-02**"),
                ("unchecked-lg03", "docs/todo-05-visualization.md", "- [x] **LG-03**", "- [ ] **LG-03**"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn("dev-log:", str(ctx.exception))

    def test_ir04_stage1_workbench_dev_log_refresh(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "ir04")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12400)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("IR-04", readings)
            tldr = build_dev_log._tldr_sentence(readings["IR-04"])

            # Compute expected active checkbox ratio dynamically from the fixture's docs/todo-0*.md.
            fx_done = 0
            fx_open = 0
            for todo_file in sorted((DOCS / "docs").glob("todo-0*.md")):
                txt = todo_file.read_text(encoding="utf-8")
                fx_done += len(re.findall(r"^- \[[xX]\] ", txt, re.M))
                fx_open += len(re.findall(r"^- \[ \] ", txt, re.M))
            fx_ratio = f"{fx_done}/{fx_done + fx_open}"

            for token in (
                "Stage-1 Workbench",
                "IR-04",
                "RD-03",
                "LY-04–LY-07",
                "CE-03",
                "LY-10/LY-11",
                "LY-09",
                "61.50 ms",
                "74.23 ms",
                "84.39 ms",
                "< 100 ms",
                "RTX 3090",
                "12/12",
                "G-03/G-04",
                "SuppressionStore",
                "LayerReconciler",
                "4/4",
                f"active docs/todo-0*.md now {fx_ratio}",
                "LLM-built / synthetic 100k-word scale verification (provisional)",
                "0 expert",
                "$0.00",
                "offline I9",
                "not a gate verdict",
                "G-01 move off (I6)",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in IR-04 TL;DR")
            self.assertIn("expert_count = 0", page)
            for banned in ("filler", "fluff", "cuttable", "trim"):
                self.assertNotIn(banned, readings["IR-04"]["tldr"].lower())
                self.assertNotIn(banned, readings["IR-04"]["row"].lower())
            self.assertNotIn("PR #", tldr, "vanity PR number must not appear in main view")

            # Deterministic build check.
            res2, page2 = self._build(DOCS, tmp_path / "ir04-2")
            self.assertEqual(page, page2)
            self.assertEqual(res["index_sha256"], res2["index_sha256"])

            # Fresh checkout compatibility (no gitignored output/, no .git).
            repo_fresh = _copy_fixture(tmp_path / "repo-ir04-fresh")
            shutil.rmtree(repo_fresh / "output")
            self.assertFalse((repo_fresh / "output").exists())
            res_fresh, page_fresh = self._build(repo_fresh, tmp_path / "out-ir04-fresh")
            build_dev_log.check_privacy(page_fresh)
            self.assertEqual(res_fresh["covers_through"], "VF-09")
            readings_fresh = {r["item"]: r for r in build_dev_log.parse_audited_readings(repo_fresh, strict=True)}
            self.assertIn("61.50 ms", readings_fresh["IR-04"]["tldr"])
            self.assertIn("74.23 ms", readings_fresh["IR-04"]["tldr"])

            # Dynamic checkbox counting: constructing 472 [x] and 174 [ ] rows renders 472/646 (never hard-coded).
            repo_472 = _copy_fixture(tmp_path / "repo-472")
            extra_done = 472 - fx_done
            extra_open = 174 - fx_open
            self.assertGreaterEqual(extra_done, 0)
            self.assertGreaterEqual(extra_open, 0)
            todo02_path = repo_472 / "docs" / "todo-02-embedding.md"
            todo02_existing = todo02_path.read_text(encoding="utf-8") if todo02_path.exists() else "# Embedding (fixture)\n\n"
            pad_lines = [f"- [x] **SYN-D{i}** `[A]` Done.\n" for i in range(extra_done)] + [
                f"- [ ] **SYN-O{i}** `[A]` Open.\n" for i in range(extra_open)
            ]
            todo02_path.write_text(todo02_existing + "".join(pad_lines), encoding="utf-8")
            readings_472 = {r["item"]: r for r in build_dev_log.parse_audited_readings(repo_472, strict=True)}
            self.assertIn("472/646", readings_472["IR-04"]["tldr"])
            self.assertIn("472/646", readings_472["IR-04"]["row"])

            # Fail-closed when IR-04 or any browser JSON artifact is missing.
            ir04_rel = "experiments/results/IR-04-fast-path-100k-latency.md"
            rd03_rel = "experiments/results/RD-03-live-suppression-browser.json"
            ly04_rel = "experiments/results/LY-04-live-confirmation-browser.json"
            ce03_rel = "experiments/results/CE-03-gate-debug-panel-browser.json"
            ly09_rel = "experiments/results/LY-09-deleted-sections-browser.json"
            for label, rel in (
                ("missing-ir04-md", ir04_rel),
                ("missing-rd03-json", rd03_rel),
                ("missing-ly04-json", ly04_rel),
                ("missing-ce03-json", ce03_rel),
                ("missing-ly09-json", ly09_rel),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    (repo / rel).unlink()
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

            # Fail-closed when IR-04 markdown lacks live-HTTP figures or provenance.
            for label, old, new in (
                ("ir04-bad-e2e-row", "| **E2E Loopback HTTP `POST /v1/batch` (`e2e_http_ms`)** | **61.50** | **74.23** | 50.42 | 63.32 | 84.39 |", "| **E2E Loopback HTTP** | bad |"),
                ("ir04-bad-expert", "`expert_count = 0`", "`expert_count = 1`"),
                ("ir04-bad-prov", "`LLM-built / synthetic 100k-word scale verification (provisional)`", "`expert-verified`"),
                ("ir04-bad-target", "| Live HTTP `R313/A902` (`POST /v1/batch` loopback `127.0.0.1`) | 61.50 | 74.23 | PASS (< 100 ms) | PASS (< 100 ms) | PASS (< 100 ms) | 2989.73 |", "| Live HTTP `R313/A902` | 61.50 | 74.23 | OVER | OVER | OVER | 2989.73 |"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, ir04_rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(ir04_rel, str(ctx.exception))

            # Fail-closed when browser JSONs fail invariants.
            for label, rel, mutator in (
                ("rd03-all-passed-false", rd03_rel, lambda d: d.__setitem__("all_passed", False)),
                ("rd03-unmark-failed", rd03_rel, lambda d: d["cases"][0].__setitem__("unmark_restored_ok", False)),
                ("ly04-layout-shift", ly04_rel, lambda d: d["cases"][0].__setitem__("max_layout_shift_px", 2)),
                ("ly04-doc-steps", ly04_rel, lambda d: d["cases"][0].__setitem__("prosemirror_doc_steps", 1)),
                ("ce03-gates-mismatch", ce03_rel, lambda d: d["cases"][0].__setitem__("total_gates_count", 10)),
                ("ly09-forgotten-zero", ly09_rel, lambda d: d["cases"][0].__setitem__("forgotten_sections_total", 0)),
                ("ly09-expert-nonzero", ly09_rel, lambda d: d.__setitem__("expert_count", 1)),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    payload = json.loads((repo / rel).read_text(encoding="utf-8"))
                    mutator(payload)
                    (repo / rel).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

            # Fail-closed when any newly closed row is unchecked in docs/todo-0*.md.
            for label, rel, old, new in (
                ("unchecked-ir04", "docs/todo-02-embedding.md", "- [x] **IR-04**", "- [ ] **IR-04**"),
                ("unchecked-rd03", "docs/todo-04-analysis.md", "- [x] **RD-03**", "- [ ] **RD-03**"),
                ("unchecked-ly04", "docs/todo-04-analysis.md", "- [x] **LY-04**", "- [ ] **LY-04**"),
                ("unchecked-ly09", "docs/todo-04-analysis.md", "- [x] **LY-09**", "- [ ] **LY-09**"),
                ("unchecked-ly11", "docs/todo-04-analysis.md", "- [x] **LY-11**", "- [ ] **LY-11**"),
                ("unchecked-ce03", "docs/todo-08-evaluation.md", "- [x] **CE-03**", "- [ ] **CE-03**"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn("dev-log:", str(ctx.exception))

    def test_vf09_proposals_dev_log_refresh(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            res, page = self._build(DOCS, tmp_path / "vf09")
            build_dev_log.check_privacy(page)
            counts = _page_counts(page)
            self.assertLessEqual(counts["bytes"], 12400)
            self.assertLessEqual(counts["bytes"], 12150, f"headroom {12400 - counts['bytes']} B")
            self.assertLessEqual(counts["words"], 1200)
            self.assertLessEqual(counts["prose"], 500)

            self.assertEqual(res["covers_through"], "VF-09")
            self.assertEqual(build_dev_log.build_line(res), f"dev-log built {self._STAMP} covers-through VF-09")
            self.assertIn("<h1>Audited through VF-09; ", page)

            readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(DOCS, strict=True)}
            self.assertIn("VF-09", readings)
            tldr = html.unescape(self._paragraph(page, "Newest results"))
            rows = self._table_rows(page)
            self.assertIn("VF-09", rows)

            fx_done = 0
            fx_open = 0
            for todo_file in sorted((DOCS / "docs").glob("todo-0*.md")):
                txt = todo_file.read_text(encoding="utf-8")
                fx_done += len(re.findall(r"^- \[[xX]\] ", txt, re.M))
                fx_open += len(re.findall(r"^- \[ \] ", txt, re.M))
            fx_ratio = f"{fx_done}/{fx_done + fx_open}"

            for token in (
                "Stage-1 proposal workflow",
                "--enable-proposals (I6)",
                "UX-01–UX-03",
                "VF-07",
                "6-axis",
                "2 ok, 4 unavailable",
                "VF-11",
                "EL-02",
                "4/4 Chromium",
                "1440x900 & 390x844",
                "light/dark",
                "0 doc steps I5",
                "0 errors",
                "0 px overflow",
                "GE-03/GE-04",
                "gemma-26b-gguf",
                "2/2 Chromium",
                "VF-08/VF-09",
                "multi-candidate switcher",
                "hidden-candidate counter/toggle",
                "non-directive ordering note",
                "LY-09/LY-11",
                "SV-02/CA-01",
                "DS-01",
                "0o600/O_NOFOLLOW",
                f"active docs/todo-0*.md now {fx_ratio}",
                "LLM-built / synthetic browser verification (provisional)",
                "0 expert",
                "$0.00 USD",
                "offline I9",
                "not a G-02/G-08 gate verdict",
            ):
                self.assertIn(token, tldr, f"missing {token!r} in VF-09 TL;DR")
            self.assertIn("expert_count = 0", page)
            self.assertIn("FastPath.forget_sections", rows["VF-09"])
            for banned in ("filler", "fluff", "cuttable", "trim"):
                self.assertNotIn(banned, readings["VF-09"]["tldr"].lower())
                self.assertNotIn(banned, readings["VF-09"]["row"].lower())
            self.assertNotIn("PR #", tldr, "vanity PR number must not appear in main view")

            # Deterministic build check.
            res2, page2 = self._build(DOCS, tmp_path / "vf09-2")
            self.assertEqual(page, page2)
            self.assertEqual(res["index_sha256"], res2["index_sha256"])

            # Fresh checkout compatibility (no gitignored output/, no .git).
            repo_fresh = _copy_fixture(tmp_path / "repo-vf09-fresh")
            shutil.rmtree(repo_fresh / "output")
            self.assertFalse((repo_fresh / "output").exists())
            res_fresh, page_fresh = self._build(repo_fresh, tmp_path / "out-vf09-fresh")
            build_dev_log.check_privacy(page_fresh)
            self.assertEqual(res_fresh["covers_through"], "VF-09")
            self.assertIn("gemma-26b-gguf", html.unescape(page_fresh))

            # Dynamic checkbox counting: constructing 472 [x] and 174 [ ] rows renders 472/646 (never hard-coded).
            repo_472 = _copy_fixture(tmp_path / "repo-vf09-472")
            extra_done = 472 - fx_done
            extra_open = 174 - fx_open
            self.assertGreaterEqual(extra_done, 0)
            self.assertGreaterEqual(extra_open, 0)
            todo02_path = repo_472 / "docs" / "todo-02-embedding.md"
            todo02_existing = todo02_path.read_text(encoding="utf-8") if todo02_path.exists() else "# Embedding (fixture)\n\n"
            pad_lines = [f"- [x] **SYN-D{i}** `[A]` Done.\n" for i in range(extra_done)] + [
                f"- [ ] **SYN-O{i}** `[A]` Open.\n" for i in range(extra_open)
            ]
            todo02_path.write_text(todo02_existing + "".join(pad_lines), encoding="utf-8")
            _res_472, page_472 = self._build(repo_472, tmp_path / "out-vf09-472")
            self.assertIn("472/646", html.unescape(self._paragraph(page_472, "Newest results")))
            self.assertIn("472/646", self._table_rows(page_472)["VF-09"])

            # Fail-closed when browser JSONs or todo-07-proposals.md are missing.
            ux_rel = "experiments/results/UX-01-03-proposal-browser.json"
            ge_rel = "experiments/results/GE-03-live-proposal-browser.json"
            prop_rel = "docs/todo-07-proposals.md"
            for label, rel in (
                ("missing-ux01-03-json", ux_rel),
                ("missing-ge03-json", ge_rel),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    (repo / rel).unlink()
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))
            with self.subTest(strict="missing-todo-07-proposals"):
                repo = _copy_fixture(tmp_path / "repo-missing-todo-07-proposals")
                (repo / prop_rel).unlink()
                vf09_entry = next(e for e in build_dev_log._READING_CATALOG if e["item"] == "VF-09")
                with self.assertRaises(SystemExit) as ctx:
                    build_dev_log._parse_single_reading(repo, vf09_entry)
                self.assertIn(prop_rel, str(ctx.exception))
                with self.assertRaises(SystemExit) as ctx_build:
                    self._build(repo, tmp_path / "out-missing-todo-07-proposals")
                self.assertIn("dev-log:", str(ctx_build.exception))

            # Fail-closed on corrupt JSON.
            for label, rel in (("corrupt-ux01-03-json", ux_rel), ("corrupt-ge03-json", ge_rel)):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    (repo / rel).write_text("{not-valid-json", encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

            # Fail-closed when browser JSON invariants fail.
            for label, rel, mutator in (
                ("ux-all-passed-false", ux_rel, lambda d: d.__setitem__("all_passed", False)),
                ("ux-expert-nonzero", ux_rel, lambda d: d["provenance"].__setitem__("expert_count", 1)),
                ("ux-cost-nonzero", ux_rel, lambda d: d["provenance"].__setitem__("cost_usd", 1.5)),
                ("ux-offline-false", ux_rel, lambda d: d["provenance"].__setitem__("offline_i9", False)),
                ("ux-overflow", ux_rel, lambda d: d["cases"][0].__setitem__("horizontal_overflow_px", 2)),
                ("ux-default-off-false", ux_rel, lambda d: d["cases"][0].__setitem__("default_off_zero_requests", False)),
                ("ux-external-req", ux_rel, lambda d: d["cases"][0].__setitem__("external_requests_count", 1)),
                ("ge-all-passed-false", ge_rel, lambda d: d.__setitem__("all_passed", False)),
                ("ge-expert-nonzero", ge_rel, lambda d: d["provenance"].__setitem__("expert_count", 1)),
                ("ge-g02-verdict-true", ge_rel, lambda d: d["provenance"].__setitem__("g02_gate_verdict", True)),
                ("ge-not-local-llm", ge_rel, lambda d: d["cases"][0].__setitem__("status_mode_local_llm", False)),
                ("ge-run-id-false", ge_rel, lambda d: d["cases"][0].__setitem__("accept_run_id_hex64", False)),
                ("ge-console-err", ge_rel, lambda d: d["cases"][0].__setitem__("console_or_page_errors_count", 1)),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    payload = json.loads((repo / rel).read_text(encoding="utf-8"))
                    mutator(payload)
                    (repo / rel).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(rel, str(ctx.exception))

            # Fail-closed when docs/todo-07-proposals.md lacks VF-08/VF-09 or GE-03/GE-04 records.
            for label, old, new in (
                ("missing-ge03-pr2002", "PR #2002): `service/proposal_bridge.py`", "PR #0000): `service/proposal_bridge.py`"),
                ("missing-ge04-pr2002", "PR #2002): local-only", "PR #0000): local-only"),
                ("missing-vf08-pr2003", "`PR #2003`): `.proposal-hidden-counter`", "`PR #0000`): `.proposal-hidden-counter`"),
                ("missing-vf09-pr2003", "`PR #2003`): `.proposal-candidates-bar`", "`PR #0000`): `.proposal-candidates-bar`"),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    self._mutate(repo, prop_rel, ((old, new),))
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(prop_rel, str(ctx.exception))

            # Synthetic public JSON fixture compatibility (decoupled from live checkout copies).
            repo_syn = _copy_fixture(tmp_path / "repo-vf09-synthetic")
            (repo_syn / ux_rel).write_text(json.dumps(_FIXTURE_UX01_03_BROWSER, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (repo_syn / ge_rel).write_text(json.dumps(_FIXTURE_GE03_LIVE_BROWSER, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            res_syn, page_syn = self._build(repo_syn, tmp_path / "out-vf09-synthetic")
            build_dev_log.check_privacy(page_syn)
            self.assertEqual(res_syn["covers_through"], "VF-09")

    def test_vf09_ge03_pr2009_multicandidate_schema_and_fail_closed(self) -> None:
        from scripts import build_dev_log

        ge_rel = "experiments/results/GE-03-live-proposal-browser.json"
        pr2009_payload = {
            **json.loads(json.dumps(_FIXTURE_GE03_LIVE_BROWSER)),
            "provenance": {
                "basis": "LLM-built / synthetic live-LLM + deterministic VF-08 multi-candidate browser verification (provisional)",
                "expert_count": 0,
                "cost_usd": 0,
                "offline_local_only": True,
                "g02_gate_verdict": False,
                "g08_gate_verdict": False,
                "note": "Provisional live local-LLM + deterministic VF-08 hidden-candidate Headless Chromium E2E verification on synthetic text only; not a G-02 or G-08 gate verdict.",
            },
            "cases_total": 4,
            "cases_passed": 4,
            "live_cases_total": 2,
            "live_cases_passed": 2,
            "deterministic_vf08_cases_total": 2,
            "deterministic_vf08_cases_passed": 2,
            "deterministic_vf08_cases": [
                {
                    "case_kind": "deterministic-vf08-hidden-reveal",
                    "viewport": "1440x900",
                    "theme": th,
                    "passed": True,
                    "candidates_bar_present": True,
                    "ordering_note_visible": True,
                    "ordering_note_zero_banned_d197": True,
                    "switched_candidate_1_to_2_zero_steps": True,
                    "hidden_toggle_show_to_hide_filtered": True,
                    "hidden_candidate_inspected_zero_steps": True,
                    "accepted_candidate_2_exact": True,
                    "accept_provenance_machine": True,
                    "undo_restored_exact_hash": True,
                    "inline_style_nodes_count": 0,
                    "banned_i8_strings_count": 0,
                    "undefined_strings_count": 0,
                    "horizontal_overflow_px": 0,
                    "console_or_page_errors_count": 0,
                    "external_requests_count": 0,
                }
                for th in ("light", "dark")
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            repo_ok = _copy_fixture(tmp_path / "repo-pr2009-ok")
            (repo_ok / ge_rel).write_text(json.dumps(pr2009_payload, indent=2) + "\n", encoding="utf-8")
            res_ok, page_ok = self._build(repo_ok, tmp_path / "out-pr2009-ok")
            build_dev_log.check_privacy(page_ok)
            self.assertEqual(res_ok["covers_through"], "VF-09")
            self.assertIn("2/2 Chromium", html.unescape(self._paragraph(page_ok, "Newest results")))

            for label, mutator in (
                ("vf08-case-failed", lambda d: d["deterministic_vf08_cases"][0].__setitem__("passed", False)),
                (
                    "vf08-hidden-toggle-false",
                    lambda d: d["deterministic_vf08_cases"][0].__setitem__("hidden_toggle_show_to_hide_filtered", False),
                ),
                (
                    "vf08-external-req",
                    lambda d: d["deterministic_vf08_cases"][0].__setitem__("external_requests_count", 1),
                ),
                ("vf08-cases-total-mismatch", lambda d: d.__setitem__("cases_total", 3)),
                ("vf08-count-mismatch", lambda d: d.__setitem__("deterministic_vf08_cases_passed", 1)),
                ("vf08-live-count-mismatch", lambda d: d.__setitem__("live_cases_total", 1)),
                ("vf08-g08-verdict-true", lambda d: d["provenance"].__setitem__("g08_gate_verdict", True)),
                (
                    "vf08-note-missing-disclaimer",
                    lambda d: d["provenance"].__setitem__(
                        "note", "Provisional live local-LLM verification on synthetic text only."
                    ),
                ),
                ("vf08-invalid-basis", lambda d: d["provenance"].__setitem__("basis", "LLM-built / unknown")),
            ):
                with self.subTest(strict=label):
                    repo = _copy_fixture(tmp_path / f"repo-{label}")
                    payload = json.loads(json.dumps(pr2009_payload))
                    mutator(payload)
                    (repo / ge_rel).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    with self.assertRaises(SystemExit) as ctx:
                        self._build(repo, tmp_path / f"out-{label}")
                    self.assertIn(ge_rel, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
