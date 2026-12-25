# Optional round supervisor

`scripts/round_supervisor.py` runs the loop unattended: one fresh Claude Code session per round,
started and watched inside the Herdr terminal multiplexer. It is an add-on. The protocol, the phase
procedures and `scripts/round.py` never depend on it; delete the script and the loop still runs by
hand. The supervisor itself is a plain process with no LLM; the only model is the per-round
orchestrator it starts.

Requirements: a POSIX system, Python 3.11+, `herdr`, `claude` and an authenticated `gh`, with the
project bootstrapped (`.agent/config.toml` present with a model table, see [Models](#models);
`.agent-runs/` ignored). Commands run from a Herdr pane (`HERDR_ENV=1`) in the project root.

## How a round turns over

1. The supervisor opens tab `round-planner-<repo>`, starts
   `claude --model <planner model> --session-id <new uuid>` as Herdr agent `round-planner-<repo>`,
   and submits the round prompt: takeoff, then one full round.
2. The orchestrator's last action is `round_supervisor.py complete --outcome continue`. It refuses
   unless `HANDOFF.md` was written this round and passes `python3 scripts/round.py check-handoff`.
   Herdr's `idle` is never taken as completion, because an orchestrator waiting on CI is idle too.
   It also refuses, except for a halt, while card c0 or c2 has no job of this project (below).
3. The supervisor sends `/exit`, closes only the tab it created, waits `gap_s`, and starts the next
   round. A new process replaces `/clear`, so the fresh context holds by construction.

## The queue check (D-102)

`complete --outcome continue` and `wait` read `gq status`. Each of c0 (GPU 1) and c2 (GPU 0) needs
a granted or queued lease of this project. Claim plain names (`llm=<model>`, `gpu.3090:1`; D-196):
a granted `llm=gemma-26b->c2.gemma-26b` counts for the card gq placed it on. For a card without one,
`complete` posts the issue "Queue empty on <card>" once per round and refuses. Queue a frozen run
and repeat the command, or, if nothing frozen can run, say why:

```sh
python3 scripts/round_supervisor.py complete --outcome continue --queue-empty-reason "<why>"
```

The reason goes into the issue note (at most 121 characters). `halt` is never refused.

- A lease is ours when its note begins with the project's name (`[supervisor] name`), or when its
  holder is the project or one of its git worktrees. So begin every note with `embed-write`,
  above all for a job started outside a worktree.
- `gpu.3090:2` counts for both cards. A lease that names no card (`gpu.3090:1`, `llm=<plain name>`
  still queued) counts for one card that has nothing else.
- If the broker cannot be reached or its answer cannot be read, `complete` warns and goes on.
- The check does not know what is frozen, starts no job and does not look at the CPU; AGENTS.md
  leaves those to the planner.

## Live work

Long work runs as Herdr lanes in their own `live-<repo>-<lane>` tabs, opened in the supervisor's
workspace. Lanes never create Herdr workspaces. The supervisor never touches them.
The round carries such a lane in `HANDOFF.md` instead of waiting, and the next takeoff finds it
there and in `.agent-runs/`. A round whose only work is such still-running lanes refreshes
`HANDOFF.md` and ends `complete --outcome wait --cause lane-running` rather than `continue`, so
a healthy lane does not trip the no-advance breaker (D-017). Anything long must be a Herdr lane, because the orchestrator's own
subagents and background commands end with its session.

Finished lanes are released by `scripts/lane_cleanup.py --go`, which `/merge-round` and
`/reconcile` run (the same pattern as the iknosreview loop's `cleanup` and `close-tabs`). It
closes a lane tab only when no pane in it is working, the lane is not carried in `HANDOFF.md`
and its worktree is finished or gone. Then it removes, with plain `git worktree remove`, each
lane worktree whose newest PR is merged or closed and none is open. It holds and reports what is
carried, dirty, unpushed, busy or without a PR. Protected tabs (planner, loop, supervisor,
manager, review server) and tabs outside the lane paths are never closed. Without `--go` it is a
dry run.

## The no-endless-wait bound

| Trigger | Default | Response |
|---|---|---|
| Transcript silent (subagents included) | 45 min | Nudge |
| No change in default branch, PR heads or round ledgers | 3 h | Nudge |
| Approval dialog unanswered | 30 min | Notify, refuse with Esc, tell the agent. Never approves |
| Qualifying planner quota notice; transcript stale for 5 polls | reset time + 120 s; 6 h if unparseable | Wait; never refuse a qualifying notice even before the silence threshold. One free nudge per round (on agy after Esc has closed its quota chooser) |
| 3 nudges with no outward progress | | Recycle: new session; takeoff rebuilds from Git |
| 3 nudges in a row that Herdr could not deliver | | Recycle, named as such; an undelivered nudge spends no nudge |
| Round active time (usage-limit waits excluded; those without a known reset only up to 6 h in total) older than | 12 h | Recycle |
| 2 consecutive recycles, or the default branch unchanged over 3 rounds | | Diagnosing round (below) |
| A planner's `--outcome halt` | | Diagnosing round (below) |
| A planner's `--outcome wait --cause C --until T` | up to 12 h (1 h when C names lanes) | Wait for T, or end early when a lane result (a file under `.agent-runs/*/results/` or `.agent-runs/*/incoming/*.json`, name or mtime; never `.tmp` files or lane logs), lane agent status, PR head or main changes (probed every `fingerprint_s`); then diagnose again. After a wait on running lanes the next round is a normal one on the default model, unless the breaker (2 consecutive recycles, or the default branch unchanged over 3 rounds) tripped: then it diagnoses for that reason |
| The same cause unresolved by 2 diagnosing rounds in a row (a planner's halt or wait cause, or the breaker's own `no-advance`/`recycled` when a diagnosing round left main unmoved). A wait on running lanes never counts: it waits up to 1 h and ends early when a lane reports (writes its `incoming/*.json` or `results/` file) | | HALT and notify, with that cause |

**Round kinds and models (D-128).**
- No round is scheduled on the strong model. **Normal** and **diagnosing** rounds (below) use the default model.
- A **stuck** round is the one use of the strong model by the supervisor (`[supervisor] strong_model` in `.agent/config.toml`; unset, it is the `consult` model of the table, else the planner's). It runs once, after a default-model diagnosing round left the breaker tripped or itself asked to halt, with a preamble saying so. If it fails too, the supervisor halts; if it ends with a wait, a later failed diagnosis halts. Only an advance of the default branch allows another, also after a supervisor restart. A halt for a reached goal or an owed operator decision never leads to one. If the strong-model start fails, the round starts on the default model with the same preamble.
- Every other round uses `[supervisor] default_model` (default `claude-opus-5-5`), passed as `--model` (D-127). The round prompt names it for Claude lanes too: a session started without a model inherits the user's own default.
- Reviews and audits, those of high-risk PRs included, run on the default model in a fresh session. For an epistemic or fundamentally critical question that affects much of the project downstream, the planner may make one bounded call through the `fable-consult` agent, its only way to that model, with its reason recorded.

**Diagnosing rounds (D-012).** No progress and failed rounds are solved by reconciliation, not by
retry. When the breaker trips, the next round gets a diagnosing preamble before the normal
instructions:
1. Reconcile the failed or empty rounds.
2. Classify the cause: `executor-limit`, `backlog-exhausted`, `blocked-on-operator`,
   `tool-broken`, `lanes-failing` or `other`.
3. Act on it: switch harness, re-rank or split rows, repair a tool, or turn a block into a
   precise owed item.

Only if only an external event can unblock every lane does the round end with `wait`, naming the
cause and when it clears. Only the operator's `stop` and `stop-after-round` halt the loop directly.
An advance of the default branch resets the cause count; a round ending `continue` without moving it
does not. A wait whose `until` is still in the future is pending, not unresolved, so a multi-day
limit waits in 12 h steps without halting; once its time has passed, the same cause escalates.
A wait on running lanes is expected (D-017), not a cause to diagnose: the round after it is a
normal round. Such rounds still count as rounds without an advance, so a loop whose default branch
stays unchanged over 3 rounds reaches a diagnosing round through lane waits too, and stays
diagnosing, one round per lane wait, until the branch advances.

Completion sentinels take precedence over usage-limit waits. A sentinel or transcript activity newer
than the wait start cancels the wait and its breaker exemption. Otherwise, planner usage-limit
screens with transcript activity stale for at least five polls take precedence over Herdr's
blocked/approval status, including weekly and session limits. The bottom-most qualifying line owns
the reset text: on that line or the next wrapped line (including a wrap after the date's comma).
A notice is recognised by its form: the message starts its line (only TUI borders, bullets or a
warning sign may precede it), and is followed by the line's end, a separator or the reset;
quotation marks or backticks anywhere on the message row disqualify it; word-internal apostrophes
are allowed. Quotes on reset continuation rows do not disqualify the original message. Legacy limit phrases require reset text; the product forms "You've hit
your … limit", "usage limit reached", "out of extra usage" and "N-hour limit reached" qualify without
it. The forms "Usage limit reached again", "Goal paused · usage limit reached" and
"spend limit reached" also qualify, with the six-hour bound when no reset can be parsed.
Thin, heavy and double vertical borders are accepted, including around wrapped resets.
Codex's generic usage-limit wording followed by "Upgrade to Pro", "Upgrade to Plus",
"To get more access now", "try again at", "try again in" or "Visit" is excluded on the same row.
A same-row period or middle-dot separator after the limit permits joining up to five following
rows, stripping vertical borders, so a suffix can wrap between words. A period wrapped to the
next row permits the join only when followed by whitespace or the row end. Without that space
(for example, a continuation beginning with ".Upgrade"), the bare message remains a notice.
Spaces before a same-row middle dot are accepted. A middle dot wrapped to the start of the next
row does not permit the join: the bare message remains a notice even before a listed Codex suffix.
An empty row stops that join.
Without that punctuation, a complete bare generic message keeps Claude detection for every listed
suffix on the next row: "Upgrade to Pro", "Upgrade to Plus", "To get more access now",
"try again at", "try again in" and "Visit". Each could be either client output or an unrelated
next message. A punctuated generic row followed immediately by such unrelated text is
indistinguishable from the Codex continuation. The "/upgrade" suffix still qualifies as Claude.
Known limits: wraps inside individual words are not joined, and a gutter glyph on each row
(such as ⎿, ● or ⚠) is not stripped from continuation rows. These can retain a Codex notice
as Claude's. Removing word boundaries or repeated bullets could consume unrelated output.
With a same-row period after the message, repeated •, · and ∙ gutter glyphs already work
because they are accepted as Codex separators. This does not cover a bare message row or a
wrapped period preceded by such a gutter glyph: those forms can retain the notice.
A wrapped period followed by whitespace and then the glyph still permits exclusion.
Unlisted suffixes are not excluded by the Codex rule: "Try again later" on a separate row or
after a middle dot retains the notice. On the same row after a period it already fails the
planner notice form and is ignored. No broader client classification is inferred from that text.
So text that only mentions a limit (this file, the script or its tests on screen, also with line
numbers or diff signs), API/recursion prose and supervisor quota news do not qualify, and neither do
warnings ("Approaching usage limit", "You've used 90% of your weekly limit"), even with a reset
time. Real dialogs retain their timeout. An unquoted copy of the exact message alone on its line
cannot be told from a notice; the transcript-silence rule still applies to it.

**agy notices (D-108).** The Antigravity CLI's own wordings qualify under the same form rule, with
or without a reset: "You've reached your … quota limit", "… quota reached" with at most two words
before it, and "N-hour … usage limit reached", each ending its sentence or its row; also the row
"Wait until quota resets …" of its quota chooser. The chooser's two heading rows do not qualify.
A reset that agy wrapped to one of the next three rows is joined; an empty row stops the join.
"Resets in 162h32m13s" is a time span from the notice's first observation, which is pinned as
described below, so it is read once although it ages on screen; a span above 32 days falls back to
`limit_max_s`. "Resets Dec 24 at 3:59 PM" is read in the supervisor's local time unless it names
UTC; Claude Code's times stay UTC. When the runner is agy and the planner is not working, the
supervisor presses Esc before the free nudge: the chooser stays open after the reset and Herdr
rejects a prompt to a blocked agent.

English reset times with an optional month/day are interpreted in UTC. A missing date means the
next occurrence, except within 15 minutes after it, when it is elapsed. The next occurrence is
waited for when it is at most 18 hours ahead at first observation; further ahead means that it
passed less than six hours ago, and the six-hour fallback applies. The selected notice's first
observation time is retained throughout the round, even if it disappears and returns, including
before transcript silence. Dated resets up to 32 days ahead are future (one monthly cycle plus a
day, including year rollover). More distant dates are treated as elapsed rather than rolling a
stale notice nearly a year forward; year search stops at next year. A stale date whose next
occurrence is within 32 days is indistinguishable from a monthly reset and can wait that long.
For waits whose pinned deadline is more than eight days after the wait start, including the
configured margin, the supervisor repeats its deadline news at the first poll at least 24 hours
after the previous line. Thus a reset exactly eight days ahead at wait start qualifies with the
default 120-second margin. There is no suppression near the deadline: a reminder can appear
at the reset time, two minutes before the wait ends with the default margin. The reminder time
survives adoption; older saved waits use their start time until the first reminder. Reminders
do not nudge, recycle, halt or change the deadline.
TUI borders (including ASCII pipes),
trailing periods, "resets at" and upgrade suffixes are tolerated. Unknown zones or malformed times
fall back to `limit_max_s` (6 h).

A parsed future deadline overrides both that bound and the round cap.
`--set limit_margin_s=SECONDS` changes the default 120-second margin.
Deadlines are pinned for each wait and survive adoption, along with the one-nudge guard and
selected notice's first observation time. A changed date on the screen during an active wait
does not move its pinned deadline, whether the new date is earlier or later. This is a known
limit of the wait rules. The dashboard and status expose the deadline.
Quota news records each start, the daily reminders described above, and each end once, naming
the end cause: reset reached, wait bound expired
(no future reset time known), round completed or planner active again. Which of the first two applies
also survives adoption.

At the first deadline a surviving planner gets one free nudge. If gone, or without transcript
activity within `settle_s` (10 min), it is recycled. Transcript activity proves recovery even
if the old line remains visible. A stale limit re-entered after that nudge waits from re-entry
for at most `limit_max_s` if its reset is absent or elapsed; a new future reset is honored.
Expiry recycles without another nudge. A later ordinary watchdog nudge would also recycle instead.
Active transcript chatter cannot bypass the round cap through blocked status. Time spent waiting
for a stated reset is excluded from that cap. Waits without a known future reset are excluded only up
to one `limit_max_s` per round in total, and their deadline never lies beyond the cap so extended.
A planner that writes hourly under an unparseable or missing reset, so that each write cancels the
wait and a new one starts, therefore ends its round within
`round_cap_s + limit_max_s + settle_s + poll_s` of its start (18 h 11 min by default), plus any waits
for stated resets. A fake-clock test shows this, also across supervisor restarts.

A limited round that waited for a stated reset which lay ahead when its wait began leaves the
breaker counters unchanged every time (main advance still resets them): the stated time bounds
that wait, so such rounds never add up to a diagnosing round or a HALT. For a limited round with
no future reset known (none stated, unreadable or already elapsed) only the first limited recycle
leaves the counters unchanged.
Another such recycle without working activity between them counts as an ordinary failure;
continued failure therefore reaches the existing diagnosing/halt path. Transcript activity more than
`settle_s` after the round start and the last nudge refunds the exemption; earlier writes do not, as
the opening prompt and the nudge write the transcript even under a limit. A five-day stale-screen
simulation ends the round after at most one nudge, within the six-hour re-entry bound plus
recognition/margin time, with at most four wait news lines (two start/end pairs), plus one
session-replacement line. An adopted wait lacking a deadline uses the six-hour bound from its
original start. Explicit operator stop still takes precedence. These rules concern the planner only,
not executor limits.

Only outward progress refunds nudges, so a session that merely keeps its transcript busy cannot
extend a round forever. A nudge that Herdr could not deliver (a non-zero return code, such as
`agent_blocked` while a chooser is open) spends no nudge: it is logged, reported in the news and
tried again after `nudge_gap_s`. Three in a row recycle the session under that reason; a delivered
nudge or outward progress resets the count. `run --set KEY=SECONDS` shortens any timer for a trial.

## Configuration

The supervisor reads `.agent/config.toml`: `[project] default_branch` (default `main`), an optional
`[supervisor] runner` (`claude` by default, or `agy` per D-108; also overridable via `--runner` on
`run` and `up`), and an optional `[supervisor] permission_mode` (default `auto`). Unattended
sessions cannot answer approval dialogs, so the mode must let a round run; the watchdog refuses any
dialog left open. When `runner = "agy"`, the supervisor starts `--kind agy` in Herdr with
`--mode auto --dangerously-skip-permissions`, tracks activity from
`~/.gemini/antigravity-cli/brain/<conversation>/.system_generated/logs/*.jsonl`, and prepends
D-108's `agy` lane guidance to the round prompt. Merges still follow `[policy] merge_authority`:
when it is not the planner's, approved PRs are parked in `HANDOFF.md` and on the dashboard as owed
to the operator. `--claude-arg` / `--agent-arg` adds flags to every session; a `--model` among them replaces `default_model` and must be a `planner` model of the table (see Models).

Herdr agent names are global across projects, so every name the supervisor uses carries the repo
slug: `[supervisor] name` if set, else the checkout's directory name (lowercased, non-alphanumerics
as `-`). Several repos can then run loops side by side. Two checkouts with the same directory name
need distinct `[supervisor] name` values; `run --dry-run` and `status` print the names, and the
supervisor refuses to adopt a planner agent whose working directory is another checkout. Tabs are
created with `--workspace "$HERDR_WORKSPACE_ID"` (the supervisor's own workspace), never the
focused one, and `run` refuses without that variable. `ROUND_SUPERVISOR_ROOT` points the supervisor at another checkout.

## Models

A CLI started without a model takes the user's own default, whatever it is that day. The loop
therefore names a model at every launch, from one table in `.agent/config.toml`
(`[supervisor.models.<harness>]`):

| Role | Used for |
|---|---|
| `planner` | the round's orchestrator, every round, diagnosing ones included; a stuck round (D-128) runs on `strong_model`, or on `consult` when that is unset |
| `increment` | executor lanes, fixes, reviews |
| `watch` | CI polling, lookups, small chores |
| `consult` | one deliberate question when the loop is badly stuck or a critical question is open; never a planned round, a lane, a review or anything scheduled. The one round it may run is a stuck one (D-128), when no `strong_model` is set |

- **`agy`.** No decision yet names its `consult` model for a whole round. Record one, or set
  `strong_model`, before `agy` runs the loop again.
- **At launch.** `run`, `up` and `run --dry-run` refuse, before anything starts, a config that is
  missing, unreadable or without this table, and a planner model the table does not list. The refusal
  names the file and the reason; `run` and `up` also post it once as an `issue` in the news. A
  running supervisor keeps the table it started with, so a later config error stops no round. A
  `strong_model` outside the table is replaced by the planner's model. Start headless lanes with
  `scripts/loop_models.py run <harness> --role <role> -- <flags>`, which pins them to the role.
- **Inside Claude sessions.** `loop_models.py run claude` passes
  `availableModels` and a denial of the `fable-consult` agent through `--settings`, so a lane and its
  subagents cannot select the consult model. The planner can start `fable-consult`, and nothing else
  on that model: it is denied as an Agent parameter. A hand-written `claude -p --model X`
  does not get this; the tracked settings below still apply to it.
- **Tracked `.claude/settings.json`.** Set `model` to the planner's model and deny
  `Agent(model:fable)` and `Agent(model:claude-fable*)`. This covers the manager's session and every
  lane worktree. The `fable-consult` agent pins its own model, so it stays available to the manager and the planner.
- **After each round.** The supervisor reads the transcripts of the planner, its subagents and the
  lane worktrees since the last check and posts one `issue` naming any model outside the table.
  Not reported: the planner's own `fable-consult` calls, and the strong model in a stuck round's main
  transcript (label `planner`). Any other subagent on it is reported as `planner subagent`: it
  inherits the round's model when its call names none. `scripts/loop_models.py audit --hours 24` does
  the same by hand for lanes. A restarted supervisor still knows the kind of the round it adopts.

Limits: codex, agy and opencode have no allow-list here, so a session of theirs could still switch
model; the audit reads Claude and Codex transcripts only, and of a planner only a Claude one. It
covers lanes whose worktree was already removed if a poll (every `fingerprint_s`) saw them. A running
supervisor keeps its old settings until it is restarted.

## Operating it

State lives in `.agent-runs/supervisor/` (`supervisor.log`, `news.jsonl`, `current.json`,
`complete.json`, `HALT`).

```sh
S=scripts/round_supervisor.py
python3 $S run --dry-run          # policy and preconditions; starts nothing
python3 $S up --for 8h            # tab round-loop-<repo>: supervisor on top, dashboard below
python3 $S status
python3 $S stop-after-round       # the normal stop
python3 $S stop-in 2h
python3 $S stop                   # halt at the next poll; the orchestrator keeps its tab
python3 $S clear-halt             # also clears stop flags and any deadline
```

The dashboard shows state, time limit, lanes, items owed by the operator and a scrollable news feed
(`j`/`k`); `s` toggles stop-after-round and `q` closes only the view. The orchestrator fills the feed
with `note` (at most 140 characters). A restarted supervisor adopts the open round rather than
starting another. `run` refuses if another Claude session is working in the checkout
(`--allow-other` overrides), if `HALT` exists, or if another supervisor holds the lock.

To watch the loop from a separate session, use the [loop-manager](commands/loop-manager.md) helper.

## First run

Check each step before the next: `--dry-run` finds the transcript directory and a working
fingerprint; one `up` round reaches `complete` only after a valid handoff; turnover closes only the
planner tab and leaves a dummy `live-<repo>-*` lane alone; the next round's takeoff lists that lane; a
killed and restarted supervisor adopts the round; then two real rounds and `stop-after-round`.
A stop leaves `HALT`; run `clear-halt` before the next `up`.
