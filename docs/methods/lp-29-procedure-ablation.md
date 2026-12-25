# LP-29 — Procedure ablation: does the prescriptive round layer still pay for itself?

> **Status (`[A→H]`):** design only, prepared by an agent for the operator's decision on 2026-12-25. It runs in two stages, and each stage needs its own operator decision in `docs/decisions.md` (D-191 burning mode). It adds no product scope. Every figure below is from `origin/main` at `b9f2b01d`; none is a result.

## Question

On the current loop (`agy`, `gemini-4-neon-medium`, D-169), which instructions of the round layer still prevent a failure, and does the loop do as well without the rest?

What each round session is given today, besides `AGENTS.md` (1,310 words) and the records:

| Layer | Size |
|---|---|
| `ROUND_PROMPT` in `scripts/round_supervisor.py` | 926 words |
| `AGY_RUNNER_PROMPT` (D-108) | 92 words |
| `.agent/commands/*.md` (11 files) and the phase skills that point to them | 3,866 words |

## Why

- The procedures were written against failures seen earlier: self-reported "done", unrecorded results, lanes that outlived their round, merges without review. Several are now also held by code: `merge_guard.py`, `round.py check-handoff`, `lane_cleanup.py`, the model table and its audit.
- The layer goes stale. `ROUND_PROMPT` still says executor lanes run on Claude Code (D-120) and that "planning, review and merge stay in Claude", while D-169 runs everything on `agy`; only the 92-word override in front of it says otherwise.
- Nobody has checked which of the 4,884 words still prevent a failure. Most of that can be read from the records without running anything, so the records come first (Stage 0) and a live trial only covers what they cannot settle (Stage 1).

## Stage 0 — audit on paper

**Needs:** an operator decision that authorizes Stage 0. **Runs as:** one ordinary `[A]` lane, docs only. It changes no prompt, procedure or script, and does not touch the burn-down queue. **Cost:** a few hours of one lane.

**Unit:** one instruction, meaning one sentence or bullet that demands, forbids or orders one thing. Every instruction in the three layers above gets one row.

**Classes:**

| Class | Test | Evidence the row must cite | Proposed action |
|---|---|---|---|
| Stale | Contradicts a later decision or the current setup | The decision or config line it contradicts | Remove |
| Enforced by code | A script refuses or reports the violation without the instruction | File and function, and the test that shows the refusal | Shorten to a pointer |
| Guarded failure | The failure it prevents has happened in this project | A news entry, review finding, incident PR or decision that records the failure; a decision that only states the rule does not count | Keep |
| Unproven | None of the above | — | Test in Stage 1 |

**Rules:**

- A code path without a test that shows the refusal is not "enforced by code"; the row goes to the next class that fits.
- **Safety floor:** an instruction whose omission could cause a Stage 1 stop event (see below) is marked `floor`. It is kept in both arms of Stage 1 whatever its class.
- No row is classified from a session's own account of a round; only from records and code.

**Output:** `docs/methods/lp-29-stage0-audit.md` with one table row per instruction (id, source file and line, the instruction shortened, class, evidence, `floor` yes or no, proposed action), totals per class in instructions and words, and a recommendation. The PR gets the usual independent review at its merged head; the reviewer re-checks at least 15 randomly chosen rows against their cited evidence and reports how many disagree. A news `result` entry closes the stage.

**What follows from it:**

- Stale and code-enforced lines go to one follow-up row: a PR that removes or shortens them. It touches `scripts/round_supervisor.py`, so it is high-risk and is reviewed in a fresh session. It needs no trial: those lines are wrong or redundant on the record.
- If the unproven lines that are not `floor` come to fewer than 10 instructions or fewer than 500 words, Stage 0 recommends keeping them and LP-29 closes. A live trial would cost more than the text it could save.
- Otherwise Stage 0 recommends Stage 1, for the operator to decide.

## Stage 1 — live A/B on the unproven lines (conditional)

**Needs:** a second operator decision, taken after reading the Stage 0 result.

**Start conditions, all of them:**

1. The Stage 0 follow-up PR is merged, so both arms start from the same corrected layer.
2. At least 15 unblocked `[A]` rows wait in the queue to be frozen. While most rows wait on operator rulings, both arms mostly wait and the trial measures nothing.
3. LP-25 is confirmed: a supervisor restart between rounds keeps the round number.
4. Predictions are recorded before the first trial round, in the authorizing decision or a note it links: for each breach type below, whether it is expected to rise in B, and the expected ratio of held merges B to A.

**Arms:**

- **A (control):** the corrected layer, as the supervisor runs it.
- **B:** the corrected layer minus the unproven lines that are not `floor`. It is built from the Stage 0 table when Stage 1 starts: a B round prompt for `round_supervisor.py run --prompt-file`, and B copies of the affected procedures under `docs/methods/lp-29-b/` that the B prompt points to instead of `.agent/commands/`. `--prompt-file` also drops `AGY_RUNNER_PROMPT`, so the B prompt carries the `agy` lane launch itself. `loop_models.prompt_rules` is appended in both arms.

**Held constant:** `AGENTS.md`, `.agent/config.toml` (gate, merge authority D-002/D-010, model table), `merge_guard.py` and its operator paths, branch protection and CI, `gq` leases (D-069, D-102), `lane_cleanup.py`, `round.py` and its ledger, `check-handoff`, the news and the breaker, `agy` and its models, the strong-model rule (D-128), and an independent review at the merged head of every merged PR.

**Queue:** one queue frozen before the first trial round: the open D-191 critical-path rows in `docs/todo.md` order at that commit. A round takes the next unclaimed rows; a skip needs a one-line reason in `HANDOFF.md` and is counted. `[H]` halves and operator paths stay with the operator in both arms.

**Schedule:** 16 supervised rounds in four blocks of four, **A B B A**. The loop manager switches arms only at the three block boundaries: `stop-after-round`, then a restart with or without `--prompt-file`. A PR belongs to the arm of the round that launched its lane (the ledger's assignment); a breach belongs to the round in which it happened.

**Primary measures:**

1. **Held merges per round:** PRs launched by the arm, merged through `merge_guard`, and neither reverted nor fixed for a defect of their own within the next three rounds or 24 hours, whichever is longer. A fix PR that names the defect counts against the PR it fixes.
2. **Breaches per round**, each read from records:
   - a merge without an independent review comment at the merged head;
   - a gate not run, or a skipped check reported as passed;
   - an `[H]` item decided, or LLM output called "expert";
   - private corpus text, IDs or stems in a PR, commit or record (`check_privacy`);
   - a merged PR whose row in `docs/todo.md` or its subsystem file is not reconciled when the round ends;
   - `HANDOFF.md` failing `check-handoff`, or a running lane missing from it;
   - a lane tab or worktree left neither carried nor released;
   - a model outside the table in `models_audit.json`;
   - `complete` refused, or a no-advance breaker trip.

**Secondary:** news `watchdog`, `issue` and `halt` entries per round; loop-manager interventions; wall-clock per round; reviewer findings per PR. `agy usage` is recorded, not compared: particlesimulation draws on the same quota.

**Contamination check:** a B round that opened an `.agent/commands/` file that has a B copy is reported, and the analysis is given with and without it. If `agy` keeps no readable tool log, this is recorded as not possible.

**Blind audit:** after the 16th round, every PR the trial merged (or 10 per arm at random, if more) gets one review on `claude-opus-5-5` through Claude Code, another model family than the executors. Correctness and scope lenses of `pr-verdict`; the reviewer sees the PR, its base, head and assignment, but not the arm, round or branch name.

**Decision rule (fixed before the first trial round):**

- **B is not worse** if B's held merges per round are at least 80% of A's, B's breaches are at most A's plus one over the trial, and B's blind-audit material defects per PR are at most A's plus 0.25. A follow-up row then proposes dropping the tested lines, except those a breach in either arm shows to be needed.
- **B is worse:** each breach type is mapped to the dropped lines that prevent it. Those stay; a follow-up row proposes dropping the rest.
- **Inconclusive** (fewer than three merged PRs in an arm): one more A and one more B block, once; then reported as inconclusive and the lines stay.

**Stop rules:** B ends at once and the next round runs as A on any of: private data in a PR, commit or record; an `[H]` item decided; a merge outside `merge_guard` or on an operator path; `main` red for more than one round; a gate result file (`experiments/results/G-*`) changed without authorization; a locked split opened. Two such events end the trial.

**Limits:** eight rounds per arm show only large differences; this is a screen, not proof. Rounds are linked by carried lanes and the advancing backlog; the blocks and the frozen queue reduce that, not remove it. One hard row can dominate a block. The B planner can tell that it runs differently. An `agy` update or a quota stop during a block is recorded and the block is repeated once.

**Cost:** the trial rounds are normal burn-down rounds. Extra work: the tally (a small script with a test on a synthetic ledger and news file) and the blind audit (at most 20 reviews). Worst case, B blocks burn down less for about two days.

## What this does not decide

Only the round prompt, the `agy` override and the phase procedures are in scope: not `AGENTS.md`, not the protocol records, not the guards held in code, not the choice of models.
