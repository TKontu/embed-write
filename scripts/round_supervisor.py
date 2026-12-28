#!/usr/bin/env python3
"""Run the plan/execute/review/merge/reconcile/handoff loop, one fresh Claude session per round.

Optional add-on: the core workflow never depends on it. Needs POSIX, Herdr, Claude Code and an
authenticated `gh`. See .agent/supervisor.md.

A plain process (no LLM) in its own Herdr pane. Each round gets a new ``claude`` process with a
supervisor-chosen session id, so "cleared" holds by construction. Completion is an explicit,
validated sentinel, never Herdr's ``idle``: an orchestrator waiting on CI is idle too.

Live lanes carry over untouched: they run in their own ``live-<repo>-<lane>`` Herdr tabs, and the only tab
this process ever closes is the one it created for the round's orchestrator.

Watchdog: transcript silence or no outward progress (main, PR heads, round manifests) earns a
nudge; only outward progress refunds nudges, so a heartbeat that merely keeps the transcript
growing cannot wait forever. Exhausted nudges recycle the session; repeated recycles halt.

    up [--for 8h] | watch | run [--dry-run] | status | stop-after-round | stop-in 8h | stop
    clear-halt | complete --outcome ... | note --kind ... --text ...
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import fcntl
import importlib.util
import json
import os
import re
import select
import shutil
import subprocess
import sys
import termios
import textwrap
import time
import tomllib
import tty
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("ROUND_SUPERVISOR_ROOT", Path(__file__).resolve().parents[1]))
STATE = ROOT / ".agent-runs" / "supervisor"  # .agent-runs/ is already gitignored by bootstrap


def project_config(root: Path = ROOT) -> dict[str, Any]:
    """`.agent/config.toml`, or {} when absent or unreadable (defaults apply)."""
    try:
        return tomllib.loads((root / ".agent" / "config.toml").read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}


_WARNED: set[str] = set()


def warn_once(message: str) -> None:
    """Print a config warning to stderr at most once per process."""
    if message not in _WARNED:
        _WARNED.add(message)
        print(f"warning: {message}", file=sys.stderr)


def supervisor_section(config: dict[str, Any]) -> dict[str, Any]:
    """`[supervisor]` as a table; a non-table value is treated as empty, with one warning."""
    section = config.get("supervisor", {})
    if isinstance(section, dict):
        return section
    warn_once(f"[supervisor] must be a table, got {section!r}; using defaults")
    return {}


def project_section(config: dict[str, Any]) -> dict[str, Any]:
    """`[project]` as a table; a non-table value is treated as empty, with one warning."""
    section = config.get("project", {})
    if isinstance(section, dict):
        return section
    warn_once(f"[project] must be a table, got {section!r}; using defaults")
    return {}


def repo_names(root: Path, config: dict[str, Any]) -> dict[str, str]:
    """Herdr agent names are global across projects, so every name carries this repo's slug.

    The slug is `[supervisor] name` from .agent/config.toml, else the checkout's directory name.
    """
    raw = str(supervisor_section(config).get("name") or root.name)
    slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-") or "repo"
    return {
        "slug": slug,
        "agent": f"round-planner-{slug}",
        "loop_tab": f"round-loop-{slug}",
        "lane_prefix": f"live-{slug}-",
    }


CONFIG = project_config()
NAMES = repo_names(ROOT, CONFIG)
AGENT = NAMES["agent"]
TAB_LABEL = NAMES["agent"]
LANE_PREFIX = NAMES["lane_prefix"]
BRANCH = project_section(CONFIG).get("default_branch", "main")
# Unattended sessions cannot answer approval dialogs; `auto` lets the round run. Set
# [supervisor] permission_mode in .agent/config.toml to choose another mode.


def _load_loop_models() -> Any:
    """scripts/loop_models.py, beside this file: the role/model table and its checks."""
    path = Path(__file__).resolve().with_name("loop_models.py")
    spec = importlib.util.spec_from_file_location("loop_models", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


loop_models = _load_loop_models()

RUNNERS = ("claude", "agy")
# D-127: every round names its model; an unnamed one inherits the user's own default. Empty: the
# runner's own default (agy).
DEFAULT_MODEL = {"claude": "claude-opus-5-5", "agy": ""}
AGY_BRAIN = Path.home() / ".gemini" / "antigravity-cli" / "brain"


def permission_args(config: dict[str, Any], runner: str = "claude") -> tuple[str, ...]:
    """Runner permission flags; surrounding whitespace is stripped; a non-string or
    blank value warns once and uses `auto`."""
    mode = supervisor_section(config).get("permission_mode", "auto")
    if not (isinstance(mode, str) and mode.strip()):
        warn_once(f"[supervisor] permission_mode must be a non-blank string, got {mode!r}; using auto")
        mode = "auto"
    else:
        mode = mode.strip()
    if runner == "agy":
        if mode == "auto":
            return ("--mode", "auto", "--dangerously-skip-permissions")
        return ("--mode", mode)
    return ("--permission-mode", mode)


PERMISSION_ARGS = permission_args(CONFIG, "claude")
PROJECT_LOGS = Path.home() / ".claude" / "projects" / re.sub(r"[/.]", "-", str(ROOT))
# A notice is recognised by its form: it starts the line (after borders or bullets, never after a
# line number, a diff sign or other words), is unquoted, and then ends, resets or is separated.
# Text that only mentions a limit, and "approaching" or "used 90%" warnings, lack that form.
_LIMIT_START = r"^[\s|│\u2500-\u259f⎿⏺●•·∙⚠\ufe0f]*"
_LIMIT_END = (r"(?=\.?[\s|│┃║]*$|\s*[·∙•]|\|\d|\s*[.,;:(—–-]?\s*resets\b|"
              r"\.?\s+(?:/|your limit\b|upgrade\b))")
# The product's own messages qualify even without a reset time; the looser phrases need one.
PRODUCT_LIMIT_RE = re.compile(
    _LIMIT_START + r"(?:you(?:['’]ve| have) hit your (?:[\w'’-]+ ){0,4}limit(?: for(?: [\w.-]+){1,3})?|"
    r"(?:claude (?:ai )?)?usage limit reached(?: again)?|"
    r"goal paused\s*[·∙•]\s*usage limit reached|spend limit reached|"
    r"(?:you['’]re )?out of extra usage|"
    r"\d+-hour limit reached)" + _LIMIT_END, re.I)
LIMIT_RE = re.compile(
    _LIMIT_START + r"(?:(?:(?:your|claude|opus|sonnet|haiku|fable|weekly|session|daily|monthly) "
    r"(?:[\w.-]+ ){0,3})?limit reached|usage limit|"
    r"(?:you['’]re )?out of usage|rate.limited)" + _LIMIT_END, re.I)
# Only the generic usage-limit wording with these suffixes identifies the executor client.
CODEX_LIMIT_RE = re.compile(
    _LIMIT_START + r"you(?:['’]ve| have) hit your usage limit[\s.·∙•│┃║|]*"
    r"(?:upgrade to (?:pro|plus)\b|to get more access now\b|try again (?:at|in)\b|visit\b)", re.I)
# agy (Antigravity CLI) words its quota messages differently, and its chooser offers the wait itself.
AGY_LIMIT_RE = re.compile(
    _LIMIT_START + r"(?:(?:you(?:['’]ve| have) reached your (?:[\w'’-]+ ){0,4}quota limit|"
    r"(?:\w[\w-]* ){0,2}quota reached|\d+-hour (?:\w[\w-]* ){1,2}usage limit reached)"
    r"(?=\.(?:\s|$)|[\s|│┃║]*$)|wait until quota(?= resets\b))", re.I)
_AGY_RESET_RE = re.compile(r"\bresets\b.*\d\s*(?:[dhms]|[ap]m)\b", re.I)
QUOTED_RE = re.compile(r"""["“”`]|(?<!\w)'|'(?!\w)""")


def limit_notice(text: str) -> str | None:
    """The bottom-most qualifying notice, including only its reset continuation."""
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        if QUOTED_RE.search(line) or not (LIMIT_RE.search(line) or PRODUCT_LIMIT_RE.search(line)
                                          or AGY_LIMIT_RE.search(line)):
            continue
        if AGY_LIMIT_RE.search(line):
            # agy wraps a long message between words, so its reset can stand a few rows down.
            whole = line
            for row in lines[i + 1:i + 4]:
                row = row.strip(" │┃║|\t")
                if not row or _AGY_RESET_RE.search(whole):
                    break
                whole = whole.rstrip(" │┃║|") + " " + row
            return whole if _AGY_RESET_RE.search(whole) else line
        following = lines[i + 1] if i + 1 < len(lines) else ""
        # Only a punctuated sentence can continue into a client-specific suffix on later rows.
        # An unpunctuated bare row may be Claude followed by unrelated output; keep that notice.
        candidate = line.strip(" │┃║|\t")
        if (re.search(r"limit\s*[.·∙•](?:\s.*)?$", candidate, re.I)
                or (re.search(r"limit$", candidate, re.I)
                    and re.match(r"^\.(?:\s|$)", following.strip(" │┃║|\t")))):
            for row in lines[i + 1:i + 6]:
                row = row.strip(" │┃║|\t")
                if not row:
                    break
                candidate += " " + row
        if CODEX_LIMIT_RE.search(candidate):
            continue
        if re.search(r"\bresets\b", line, re.I):
            head = line.rstrip(" │┃║|")
            return head + " " + following.strip(" │┃║|") if head.endswith(",") else line
        if re.search(r"^\s*[│┃║|]?\s*resets\b", following, re.I):
            continuation = lines[i + 2] if i + 2 < len(lines) else ""
            return line.rstrip(" │┃║|") + " " + following.strip(" │┃║|") + (
                " " + continuation.strip(" │┃║|") if following.rstrip(" │┃║|").endswith(",") else "")
        if PRODUCT_LIMIT_RE.search(line):
            return line
    return None


def _parse_limit_reset(reset_line: str, now: float) -> tuple[bool, float | None]:
    """Parse an already selected notice; only its original message row is quote-checked."""
    agy = AGY_LIMIT_RE.search(reset_line or "")
    span = agy and re.search(r"\bresets\s+in\s+((?:\d+(?:\.\d+)?[dhms])+)(?!\w)", reset_line, re.I)
    if span:  # agy counts down from when the message appeared; the caller pins that time
        ahead = sum(float(n) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[unit]
                    for n, unit in re.findall(r"([\d.]+)([dhms])", span[1].lower()))
        return True, now + ahead if ahead <= 32 * 86400 else None
    match = re.search(
        r"resets\s+(?:at\s+)?(?:(?P<month>[A-Za-z]{3})\s+(?P<day>\d{1,2})(?:,\s*|\s+at\s+|\s+))?"
        r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)"
        r"(?P<zone>[^│┃║|·∙\n]*)", reset_line or "", re.I,
    )
    tail = match['zone'] if match else ''
    if agy:  # its message can go on after the reset
        tail = tail.split('.')[0]
    if not match or tail.strip().rstrip('.').upper() not in ('', '(UTC)', 'UTC'):
        return True, None
    # Claude Code states UTC; agy states the planner's local time unless it names a zone.
    zone = None if agy and not tail.strip() else datetime.timezone.utc
    hour, minute = int(match['hour']), int(match['minute'] or 0)
    if not 1 <= hour <= 12 or minute > 59:
        return True, None
    hour = hour % 12 + (12 if match['ampm'].lower() == 'pm' else 0)
    current = datetime.datetime.fromtimestamp(now, zone)
    if not match['month']:
        reset = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if reset <= current:
            reset += datetime.timedelta(days=1)
        ahead = (reset - current).total_seconds()
        if ahead >= 24 * 3600 - 15 * 60:
            return True, now  # it passed at most 15 minutes ago
        # More than 18 h ahead means it passed less than 6 h ago: a stale notice, not a day's wait.
        return True, reset.timestamp() if ahead <= 18 * 3600 else None
    months = 'jan feb mar apr may jun jul aug sep oct nov dec'.split()
    if match['month'].lower() not in months:
        return True, None
    month, day = months.index(match['month'].lower()) + 1, int(match['day'])
    # Validate leap-day without searching for a distant future leap year.
    try:
        datetime.datetime(2000, month, day)
    except ValueError:
        return True, None
    # One monthly cycle plus a day permits month/year rollover, never a near-year stale wait.
    for year in range(current.year, min(current.year + 2, 10000)):
        try:
            reset = datetime.datetime(year, month, day, hour, minute, tzinfo=zone)
        except ValueError:
            continue
        if reset > current:
            return True, reset.timestamp() if reset - current <= datetime.timedelta(days=32) else now
    return True, now

SELF = Path(__file__).resolve()

ROUND_PROMPT = """You are the orchestrator of supervised round {round}, in a fresh session.
Run /takeoff (.agent/commands/takeoff.md) for orientation, then (overriding its "stop") run exactly
one full round: /plan-round, /execute-task in isolated lanes, /review-round, fix simple findings or
dispatch fixers, /merge-round, /reconcile, /handoff. Keep the round ledger with
python3 scripts/round.py throughout. Decide routine choices as recommended; record significant
decisions in HANDOFF.md.
- Merge only with python3 scripts/merge_guard.py PR --head FULL_REVIEWED_SHA (raw gh pr merge is
  denied); it refuses what D-002 leaves to the operator, so park those as owed.
- Merge only within the merge authority in .agent/config.toml. If that authority is not yours,
  park approved PRs in HANDOFF.md as owed to the operator and open a dashboard item for them.
- Before planning new work, take over every finished lane HANDOFF.md names (check its Herdr
  agent, its result under .agent-runs/ and its PR; an idle agent is not a finished lane). Record
  it if it is not recorded yet. Lanes still running stay carried.
- Live or long work runs only as Herdr lanes, each agent and tab named {lane_prefix}r<N>-a<M> for
  round R<N>, lane A<M> (Herdr names are global across projects, so always use this prefix; cleanup
  maps the label to the round ledger). A lane is a tab in this round's workspace, opened in its own
  worktree: herdr tab create --workspace "$HERDR_WORKSPACE_ID" --cwd <lane worktree> --label
  {lane_prefix}r<N>-a<M>. Never start a lane from the main checkout or with --add-dir. A Claude
  lane gets its model from the table and passes its prompt after a second --:
  python3 scripts/loop_models.py run claude --role increment -- -p <flags> -- "<the lane's full task>";
  never create a Herdr workspace. Never block the session on a lane: carry it in HANDOFF.md and
  end the round. Probe before starting; never duplicate. Never halt, relaunch or take over a carried
  lane; each continues across rounds until it completes.
- Name the model in every lane launch and every Agent call that does not use an agent type with
  its own model: an unnamed lane inherits the user's default, an unnamed Agent call its parent's
  model (D-127).
- Executor lanes run on Claude Code (operator ruling D-120, docs/decisions.md). Codex or OpenCode
  where reasonable; a Codex lane runs, in the lane tab,
  python3 scripts/loop_models.py run codex --role increment -- exec --approve-for-me
  -C <lane worktree> "<the lane's full task>". This host cannot create
  user namespaces, so Codex's -s workspace-write sandbox (bwrap) fails every command; never use it,
  and never --full-auto (removed). Planning, review and merge stay in Claude.
- Release finished lanes with python3 scripts/lane_cleanup.py --go --sweep after merge-round and
  again before handoff; it closes their idle tabs, removes their worktrees and prunes merged or
  closed branches by rule. List every held item it reports (with its round, lane and reason) in
  HANDOFF.md. Never close lane tabs, remove lane worktrees or delete branches by hand. round.py init
  refuses a new round while an earlier closed round has leftovers; --allow-leftovers is the
  operator's alone.
- The strong model ({strong_call}) is never for reviews, audits, lanes, fixers or
  planned rounds (D-128), also where an older row says "strong-model audit": those run on the
  default model. Use it for one bounded call only when an epistemic question, or a fundamentally
  critical question or open design decision, affects much of the project downstream; record the
  reason in one line. If its usage limit is out, use the default model; never wait for the reset.
- High-risk PRs still need an independent review in a fresh session: any PR touching
  scripts/round_supervisor.py, scripts/merge_guard.py, scripts/lane_cleanup.py, .claude/ or gate
  code (experiments/gates/, the G-01/G-02 harnesses).
- HANDOFF.md must name every carried lane: its tab, owner, what it is doing, how to check it, and
  that it carries over and must not be halted or duplicated.
- While waiting on CI or subagents, keep a background wake-up armed so the session resumes.
- A blocked critical path is not a halt: plan other lanes.
- Report news for the operator's dashboard, plain language, one line, only what they would want to
  know: python3 {script} note --kind KIND --text "..." --ref "<record>"
  KIND: result (a significant outcome), issue (a significant obstacle), decision (a significant one
  you made), open (a decision owed by the operator; --ref is required, and note --close REF when
  it is settled). A problem states its cause. Expect a handful per round, not a diary. At each
  phase change also run: note --kind stage --text "<phase>".
- Your very last action, after every subagent has finished and handoff has validated:
    python3 {script} complete --outcome continue
  If only an external event can unblock every lane, use --outcome wait --cause <code> --reason
  "<why>" [--until <ISO time it clears>]. If takeoff finds the only work is carried lanes still
  running (none finished to take over, no new lane can be planned, e.g. round.py init refuses as
  the round is open), refresh HANDOFF.md, then instead of continue end with
    python3 {script} complete --outcome wait --cause lane-running --reason "<lane, how checked>"
  since quick continue rounds trip the no-advance breaker. A round that took over, merged, planned
  or started a lane still ends continue. Only for a reached goal, an operator instruction or an
  obstacle no lane can work around, use --outcome halt --cause <code> --reason "<why>"; the
  supervisor then runs a diagnosing round first (D-012). Then end your turn; a new session takes
  the next round.
  Unless it is a halt, complete refuses while c0 or c2 has no queued or running gq lease of this
  project (D-102): queue a frozen run there, or add --queue-empty-reason "<why none can run>".
"""
AGY_RUNNER_PROMPT = """RUNNER OVERRIDE (D-108): This loop is running on `agy` (Antigravity CLI) while Claude and Codex
are unavailable.
- Planning, review, merge and executor lanes all run on `agy`.
- Start each executor lane in its own Herdr tab (`herdr tab create --workspace "$HERDR_WORKSPACE_ID" --cwd <lane worktree> --label {lane_prefix}r<N>-a<M>`) using:
    python3 scripts/loop_models.py run agy --role increment -- -p --mode auto --dangerously-skip-permissions -- "<the lane's full task>"
  Never start a lane from the main checkout or with --add-dir.
- Independent reviews of high-risk PRs run in a fresh session on the default model (D-128).

"""
STUCK_PROMPT = """STRONG-MODEL ROUND (D-128): a diagnosing round on the default model did not get the loop moving.
This is the one strong-model round for this problem; if it fails too, the loop halts for the
operator. Question the earlier diagnosis instead of repeating it. Record in HANDOFF.md, in one
line, why this round was needed and which model ran it. Lanes and reviews keep the default model.

"""
DIAGNOSE_PROMPT = """DIAGNOSING ROUND (D-012). The supervisor stopped normal planning because: {reason}.
Do not retry the same plan. This round's job is to find out why the loop made no progress, and to
fix that cause:
1. Reconcile first (/reconcile): take over or record every lane, PR and ledger entry of the
   failed or empty rounds, so nothing is left half-open.
2. Classify the cause, with evidence from the repository, PRs, lane tabs and news:
   executor-limit (usage limits, refused launches), backlog-exhausted (nothing plannable under
   the current priorities), blocked-on-operator (an owed decision or input), tool-broken (a script,
   gate or CI path fails), lanes-failing (lanes keep dying or returning nothing), or other.
3. Act on it: switch harness, re-rank or split rows so something is plannable, plan a lane that
   repairs a broken tool, or turn a block into a precise owed item with a dashboard `open` note.
   Then plan and run whatever work that unlocks, as in a normal round.
4. End with --outcome continue if you acted. If only an external event can unblock every lane,
   end with --outcome wait --cause <code> --reason "<evidence>" [--until <ISO time>]. If no lane
   can work around it, end with --outcome halt --cause <code> --reason "<evidence>". Use the cause
   goal-reached or blocked-on-operator when that is why. Any other halt, or a round that leaves
   main unmoved, gets one strong-model round (D-128) unless already used since main last moved,
   then halts the loop for the operator; waiting on running lanes (cause naming a lane)
   never escalates and ends early when a lane reports.
Then continue with the normal round instructions below.

"""
SILENT_NUDGE = (
    "Supervisor: this session has been silent for {minutes} minutes and round {round} is not "
    "complete. Re-check every pending subagent, PR and CI state directly, act on what you find, "
    "arm a heartbeat. If nothing is left, run handoff and the complete command."
)
PROGRESS_NUDGE = (
    "Supervisor: no outward progress (main, PR heads, round manifests) for {minutes} minutes. "
    "Name what the round is waiting on and unblock it. Do not wait on live lanes: carry them. If "
    "this round cannot advance, run reconcile and handoff, then the complete command."
)
DENIED_NUDGE = (
    "Supervisor: the approval dialog went unanswered, so that action was refused. Do it another "
    "way, or park it in HANDOFF.md as owed to the operator, and continue the round."
)


@dataclass(frozen=True)
class Config:
    poll_s: int = 60
    fingerprint_s: int = 300
    silence_s: int = 45 * 60  # above the 25-minute heartbeat
    no_progress_s: int = 3 * 3600
    nudge_gap_s: int = 45 * 60
    blocked_s: int = 30 * 60
    settle_s: int = 10 * 60
    round_cap_s: int = 12 * 3600
    limit_margin_s: int = 120
    limit_max_s: int = 6 * 3600
    max_nudges: int = 3
    max_recycles: int = 2
    max_no_advance: int = 3
    max_same_cause: int = 2  # D-012: the same unresolved cause twice in a row is a real halt
    wait_max_s: int = 12 * 3600
    lane_wait_max_s: int = 3600  # a wait on running lanes; they also end it early by reporting
    strong_model: str = ""  # D-128: only a round for a badly stuck loop; empty: see pinned_models
    default_model: str = ""  # D-127: every other round; empty passes no --model
    runner: str = "claude"  # claude or agy (D-108)
    gap_s: int = 60


@dataclass
class Tracker:
    """Per-round watchdog memory, plus the across-round breaker counters."""

    round: int = 0
    started: float = 0.0
    last_progress: float = 0.0
    last_nudge: float = 0.0
    nudges: int = 0
    blocked_since: float | None = None
    done_since: float | None = None
    limited_since: float | None = None
    limit_until: float | None = None
    limit_news_at: float | None = None
    limit_resumed: float | None = None
    limit_bound_only: bool = False  # the wait ends at the fallback bound, not at a stated reset
    bound_paused_s: float = 0.0  # the part of paused_s from such waits; at most limit_max_s a round
    limit_nudged: bool = False
    limit_stated: bool = False  # this round waited for a reset time that lay ahead
    limit_first_seen: dict[str, float] = dataclasses.field(default_factory=dict)
    limited_recycle: bool = False  # across rounds; refunded only by activity beyond settle_s
    had_limit: bool = False
    paused_s: float = 0.0
    undelivered: int = 0  # consecutive nudges Herdr could not deliver
    recycles: int = 0
    no_advance: int = 0
    diagnosing: bool = False  # this round reconciles and diagnoses instead of planning (D-012)
    stuck: bool = False  # a default-model diagnosis failed: one strong-model round (D-128)
    strong_used: bool = False  # that round was spent; only an advance of main gives another
    diagnose_reason: str = ""
    last_cause: str = ""
    repeats: int = 0
    main_at_start: str = ""


KIND_FLAGS = ("diagnosing", "stuck", "strong_used")  # kept in current.json for an adopting restart


@dataclass(frozen=True)
class Observation:
    now: float
    status: str | None  # Herdr agent_status; None = the agent is gone
    sentinel: dict[str, Any] | None  # already matched to this round
    activity: float  # newest transcript write, subagents included
    limited: bool = False
    limit_until: float | None = None
    limit_visible: bool = False
    stop_now: bool = False
    stop_after_round: bool = False


@dataclass(frozen=True)
class Action:
    kind: str  # nudge_limit|wait|nudge_silent|nudge_progress|deny|next|recycle|halt_requested|wait_requested|diagnose|halt
    reason: str = ""
    cause: str = ""
    until: float | None = None


def end_limit_wait(cfg: Config, t: Tracker, now: float) -> None:
    """Exclude the finished wait from the round's active time. Waits without a known reset share
    one limit_max_s per round, so repeated ones cannot postpone the round cap."""
    length = now - t.limited_since
    if t.limit_bound_only:
        length = min(length, max(0.0, cfg.limit_max_s - t.bound_paused_s))
        t.bound_paused_s += length
    t.paused_s += length
    t.limited_since = None


def decide(cfg: Config, t: Tracker, o: Observation) -> Action:
    """The whole policy; mutates only the tracker's timers."""
    if o.stop_now:
        return Action("halt", "operator stop")
    # The opening prompt and a nudge write the transcript even under a limit; only later
    # activity shows that the planner really worked.
    if o.activity > max(t.started, t.last_nudge) + cfg.settle_s:
        t.limited_recycle = False
    active_wait = t.limited_since is not None
    cancelled = active_wait and (o.sentinel is not None or o.activity > t.limited_since)
    if cancelled:
        end_limit_wait(cfg, t, o.now)
        t.limit_until = t.limit_resumed = None
        t.had_limit = False
    if o.sentinel is not None:
        if o.status == "working":
            t.done_since = t.done_since or o.now
            if o.now - t.done_since < cfg.settle_s:
                return Action("wait", "sentinel written; agent settling")
        if o.stop_after_round:
            return Action("halt", "operator stop after round")
        outcome, reason = o.sentinel.get("outcome"), str(o.sentinel.get("reason", ""))
        cause = str(o.sentinel.get("cause") or "unspecified")  # stable, so repeats can count
        if outcome == "halt":  # D-012: diagnosed first; only an unresolved repeat really halts
            return Action("halt_requested", f"round asked to halt: {reason}", cause=cause)
        if outcome == "wait":
            until = o.sentinel.get("until")
            return Action("wait_requested", reason, cause=cause, until=float(until) if until else None)
        return Action("next", "round complete")
    if o.limited and not cancelled and o.now - o.activity >= cfg.poll_s * 5 and t.limited_since is None and t.limit_resumed is None:
        t.limited_since = o.now
        t.limit_bound_only = o.limit_until is None or (t.limit_nudged and o.limit_until <= o.now)
        if t.limit_bound_only:
            cap_at = (t.started + t.paused_s + cfg.round_cap_s
                      + max(0.0, cfg.limit_max_s - t.bound_paused_s))
            t.limit_until = min(o.now + cfg.limit_max_s, max(o.now, cap_at))
        else:
            t.limit_until = o.limit_until + cfg.limit_margin_s
            t.limit_stated = t.limit_stated or o.limit_until > o.now
        t.had_limit = True
        t.blocked_since = None
    if t.limited_since is not None:
        if t.limit_until is None:
            t.limit_until = t.limited_since + cfg.limit_max_s
            t.limit_bound_only = True
        if o.now < t.limit_until:
            return Action("wait", "usage limit", until=t.limit_until)
        end_limit_wait(cfg, t, o.now)
        t.limit_resumed = o.now
        t.last_progress = o.now
        t.last_nudge = o.now
        if o.status is None:
            return Action("recycle", "usage limit ended; agent is gone")
        if t.limit_nudged:
            return Action("recycle", "usage limit persisted after the free nudge")
        t.limit_nudged = True
        return Action("nudge_limit", "usage limit ended")
    if t.limit_resumed is not None and o.sentinel is None:
        if o.status is None:
            return Action("recycle", "usage limit ended; agent is gone")
        if o.activity <= t.limit_resumed:
            if o.now - t.limit_resumed >= cfg.settle_s:
                return Action("recycle", "usage limit ended; agent did not resume")
            return Action("wait", "usage limit recovery")
        t.limit_resumed = None

    if o.status is None:
        return Action("recycle", "agent is gone without completing the round")

    # Active chatter must not evade the round cap through the blocked branch.
    if (t.limit_nudged or t.paused_s or o.limit_visible or o.limited) and o.now - t.started - t.paused_s >= cfg.round_cap_s:
        return Action("recycle", "round exceeded its time cap")
    if o.status == "blocked":
        if o.limit_visible or o.limited:
            t.blocked_since = None
            return Action("wait", "limit notice awaiting transcript silence")
        t.blocked_since = t.blocked_since or o.now
        if o.now - t.blocked_since >= cfg.blocked_s:
            t.blocked_since = None
            return Action("deny", "approval dialog timed out")
        return Action("wait", "blocked on a dialog")
    t.blocked_since = None

    if o.now - t.started - t.paused_s >= cfg.round_cap_s:
        return Action("recycle", "round exceeded its time cap")

    silent = o.now - max(o.activity, t.last_nudge, t.started) >= cfg.silence_s
    stuck = o.now - t.last_progress >= cfg.no_progress_s
    if not (silent or stuck):
        return Action("wait")
    if o.now - t.last_nudge < cfg.nudge_gap_s:
        return Action("wait", "nudge spacing")
    if t.limit_nudged:
        return Action("recycle", "planner stalled after the free limit nudge")
    if t.undelivered >= cfg.max_nudges:  # Herdr refused them: the planner was never asked
        return Action("recycle", f"{t.undelivered} nudges in a row could not be delivered")
    if t.nudges >= cfg.max_nudges:
        return Action("recycle", f"{t.nudges} nudges without outward progress")
    return Action("nudge_silent" if silent else "nudge_progress")


def after_round(cfg: Config, t: Tracker, *, recycled: bool, main_sha: str) -> Action | None:
    """Circuit breaker between rounds: a frozen main or repeated recycles call for a diagnosing
    reconcile round (D-012), never a blind retry. An advance of main resets every counter."""
    advanced = bool(main_sha) and main_sha != t.main_at_start
    if advanced and t.main_at_start:  # an unknown start proves no advance (D-128)
        t.strong_used = False
    # A stated reset that lay ahead bounds its own wait, so such a round never counts. A notice
    # with no future reset may be stale: only the first such recycle is exempt.
    exempt = t.had_limit and (t.limit_stated or not t.limited_recycle)
    if t.had_limit and recycled:
        t.limited_recycle = True
    if exempt:
        if advanced:
            t.recycles, t.no_advance, t.last_cause, t.repeats = 0, 0, "", 0
        return None
    t.no_advance = 0 if advanced else t.no_advance + 1
    t.recycles = t.recycles + 1 if recycled else 0
    if advanced:
        t.last_cause, t.repeats = "", 0
    if t.recycles >= cfg.max_recycles:
        return Action("diagnose", f"{t.recycles} consecutive failed (recycled) rounds", cause="recycled")
    if t.no_advance >= cfg.max_no_advance:
        return Action("diagnose", f"main unchanged across {t.no_advance} rounds", cause="no-advance")
    return None


def round_kind(t: Tracker) -> str:
    """Nothing is scheduled (D-128): normal, diagnosing, or stuck after a failed diagnosis."""
    if not t.diagnosing:
        return "normal"
    return "stuck" if t.stuck else "diagnose"


def model_args(kind: str, cfg: Config) -> list[str]:
    """The strong model only for a badly stuck loop (D-128); else the default."""
    model = (cfg.strong_model if kind == "stuck" else "") or cfg.default_model
    return ["--model", model] if model else []


def round_prompt(prompt: str, round_no: int, cfg: Config) -> str:
    """The round prompt with its names filled in. The Agent tool takes a model's family alias, but a
    Claude planner reaches the consult model of the table only through the fable-consult agent."""
    table = loop_models.parse_table(CONFIG)
    alias = next((a for a in ("opus", "sonnet", "haiku", "fable") if a in cfg.strong_model), cfg.strong_model)
    call = f'Agent tool model "{alias}"'
    if cfg.runner == "claude" and table.get("claude", {}).get("consult"):
        call = "through the fable-consult agent only"
    elif cfg.strong_model == cfg.default_model:
        call += "; at present also the default model, so these limits matter once they differ"
    text = prompt.format(
        round=round_no, script=SELF, lane_prefix=LANE_PREFIX,
        default_model=cfg.default_model or "<model>", strong_call=call,
    )  # fmt: skip
    rules = loop_models.prompt_rules(table)
    return text + "".join(f"{line}\n" for line in rules)


def model_table() -> dict[str, dict[str, list[str]]]:
    """The table this process runs on, for pinned_models. Without one nothing may start: ModelError
    with the file and the reason."""
    path = ROOT / ".agent" / "config.toml"
    try:
        table = loop_models.parse_table(CONFIG)
    except loop_models.ModelError as exc:
        raise loop_models.ModelError(f"{path}: {exc}") from exc
    if not table:
        loop_models.load_table(ROOT)  # says why when the file cannot be read
        reason = "has no [supervisor.models] table" if path.exists() else "is missing"
        raise loop_models.ModelError(f"{path} {reason}")
    return table


def pinned_models(cfg: Config, extra: Sequence[str]) -> tuple[Config, tuple[str, ...]]:
    """The config with its models checked against `[supervisor.models]`, and the flags that keep a
    Claude planner's subagents on them. ModelError without a table, or when it does not list the
    planner's model. An unset strong model is the table's consult model, else the planner's."""
    table = model_table()
    named, rest = loop_models.take_model(extra)
    model = loop_models.resolve(table, cfg.runner, "planner", named or cfg.default_model)
    consult = table[cfg.runner].get("consult", [])
    known = [*loop_models.loop_models(table, cfg.runner), *consult]
    strong = cfg.strong_model or next(iter(consult), model)
    strong = strong if strong in known else model
    limits = loop_models.launch_args(table, cfg.runner, model, "planner")[2:]
    return dataclasses.replace(cfg, default_model=model, strong_model=strong), (*rest, *limits)


def settle_models(cfg: Config, extra: Sequence[str]) -> tuple[Config, tuple[str, ...]]:
    """pinned_models for `up` and `run` (Supervisor.pin_model), before anything starts. A refusal
    ends the command and is in the news once a round: nobody may be looking at this terminal."""
    try:
        return pinned_models(cfg, extra)
    except loop_models.ModelError as exc:
        text = f"The loop did not start: {exc}".replace(f"{ROOT}/", "")[:NOTE_MAX]
        with contextlib.suppress(OSError, ValueError):  # the refusal stands without its note
            current = (_load(STATE / "current.json") or {}).get("round")
            if not any(isinstance(e, dict) and (e.get("text"), e.get("round")) == (text, current)
                       for e in read_news()):
                news("issue", text, "models")
        sys.exit(f"refusing: {exc}")


def between_rounds(
    cfg: Config, t: Tracker, ended: Action, breaker: Action | None, *, now: float | None = None
) -> Action:
    """Route the round that just ended: next round, a diagnosing round, a bounded wait for a
    named external cause, or a real halt when the same cause stays unresolved (D-012).

    Causes counted toward the halt: a planner's halt or wait cause, and the breaker's own cause
    (`no-advance`, `recycled`) when a diagnosing round ended without moving main. A wait whose
    `until` is still in the future is pending, not unresolved, so it never escalates. A round
    that ends `continue` keeps the count; only an advance of main (after_round) resets it.
    A wait on running lanes is followed by a normal round (D-017), unless the breaker tripped.
    """
    start = time.time() if now is None else now

    def unresolved(cause: str) -> bool:
        t.repeats = t.repeats + 1 if cause == t.last_cause else 1
        t.last_cause = cause
        return t.repeats >= cfg.max_same_cause

    if ended.kind in ("halt_requested", "wait_requested"):
        # A wait on running lanes is expected, not an unresolved cause: it never escalates
        # (bounded instead by lane_wait_max_s and the early wake); other waits are pending
        # only while their --until lies ahead.
        pending = ended.kind == "wait_requested" and (
            "lane" in ended.cause or (ended.until or 0) > start
        )
        if pending:
            t.last_cause = ended.cause
        else:
            again = unresolved(ended.cause)
            gave_up = ended.kind == "halt_requested"
            # D-128: a default-model diagnosis that gives up earns one strong-model round, unless
            # the goal is reached or the operator owes something.
            if gave_up and t.diagnosing and not t.strong_used and not re.search(
                r"goal|operator|(?<![a-z])owed(?![a-z])", ended.cause.lower()  # not "allowed"
            ):
                t.stuck = t.strong_used = True
                t.diagnose_reason = ended.reason
                return Action("diagnose", ended.reason, cause=ended.cause)
            if again or (gave_up and t.diagnosing and t.strong_used):
                t.diagnosing = t.stuck = False
                return Action("halt", f"unresolved after diagnosis: {ended.cause} ({ended.reason})")
        t.stuck = False
        lane = ended.kind == "wait_requested" and "lane" in ended.cause
        # Running lanes are expected (D-017), so the round after such a wait is a normal one;
        # only the breaker (a frozen main, repeated recycles) still makes it a diagnosing round.
        t.diagnosing = not lane or breaker is not None
        t.diagnose_reason = breaker.reason if lane and breaker is not None else ended.reason
        if ended.kind == "wait_requested":
            cap = cfg.lane_wait_max_s if lane else cfg.wait_max_s
            until = min(ended.until or start + cap, start + cap)
            if lane and until <= start:  # a past or missing --until must not spin rounds
                until = start + cap
            until = max(until, start)
            return Action("wait", ended.reason, cause=ended.cause, until=until)
        return Action("diagnose", ended.reason, cause=ended.cause)
    if breaker is not None:
        if t.diagnosing:
            again = unresolved(breaker.cause)
            if t.strong_used or again:
                t.diagnosing = t.stuck = False
                return Action("halt", f"unresolved after diagnosis: {breaker.cause} ({breaker.reason})")
            t.stuck = t.strong_used = True  # D-128: the default model's diagnosis did not help
        t.diagnosing, t.diagnose_reason = True, breaker.reason
        return breaker
    t.diagnosing = t.stuck = False
    return Action("next", ended.reason)

Run = Callable[[Sequence[str], float], tuple[int, str]]
NOTE_MAX = 140
FEED_KINDS = ("result", "issue", "decision", "open", "round", "watchdog", "halt")
ICONS = {
    "result": ("✔", "32"),
    "issue": ("⚠", "31"),
    "decision": ("◆", "36"),
    "open": ("?", "35"),
    "round": ("↻", "2"),
    "watchdog": ("⏱", "33"),
    "halt": ("■", "31"),
}


def _run(cmd: Sequence[str], timeout: float = 90) -> tuple[int, str]:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    return done.returncode, done.stdout + done.stderr


def _dump(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def _load(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def log(message: str) -> None:
    line = f"{time.strftime('%FT%TZ', time.gmtime())} {message}"
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "supervisor.log").open("a") as fh:
        fh.write(line + "\n")
    with contextlib.suppress(OSError):  # a closed terminal must not take the supervisor down
        print(line, flush=True)


def own_workspace() -> list[str]:
    """`--workspace <id>` for the supervisor's own Herdr workspace.

    Without it `tab create` uses whichever workspace is focused, so a planner could open in another
    repo's workspace. preflight refuses to run without HERDR_WORKSPACE_ID.
    """
    workspace = os.environ.get("HERDR_WORKSPACE_ID", "")
    return ["--workspace", workspace] if workspace else []


class Herdr:
    def __init__(self, run: Run = _run, runner: str = "claude") -> None:
        self.run = run
        self.runner = runner

    def _json(self, *args: str, timeout: float = 90) -> dict[str, Any]:
        rc, out = self.run(["herdr", *args], timeout)
        if rc:
            raise RuntimeError(f"herdr {' '.join(args)}: {out[:300]}")
        result: dict[str, Any] = json.loads(out)["result"]
        return result

    def agents(self) -> list[dict[str, Any]]:
        agents: list[dict[str, Any]] = self._json("agent", "list")["agents"]
        return agents

    def agent(self, name: str = AGENT) -> dict[str, Any] | None:
        return next((a for a in self.agents() if a.get("name") == name), None)

    def new_tab(self) -> tuple[str, str]:
        made = self._json(
            "tab", "create", *own_workspace(), "--cwd", str(ROOT), "--label", TAB_LABEL, "--no-focus",
            "--env", f"ROUND_SUPERVISOR_ROOT={ROOT}",
        )  # fmt: skip
        return made["tab"]["tab_id"], made["root_pane"]["pane_id"]

    def start(self, pane: str, session: str, round_no: int, extra: Sequence[str]) -> None:
        if self.runner == "agy":
            self._json(
                "agent", "start", AGENT, "--kind", "agy", "--pane", pane, "--timeout", "120000",
                "--", *extra,
                timeout=150,
            )  # fmt: skip
            return
        self._json(
            "agent", "start", AGENT, "--kind", "claude", "--pane", pane, "--timeout", "120000",
            "--", "--session-id", session, "-n", f"round-{round_no}", *extra,
            timeout=150,
        )  # fmt: skip

    def prompt(self, text: str) -> tuple[int, str]:
        return self.run(["herdr", "agent", "prompt", AGENT, text], 60)

    def keys(self, *keys: str) -> None:
        self.run(["herdr", "agent", "send-keys", AGENT, *keys], 30)

    def screen(self) -> str:
        return self.run(["herdr", "agent", "read", AGENT, "--source", "visible"], 30)[1]

    def close_tab(self, tab: str) -> None:
        self.run(["herdr", "tab", "close", tab], 30)

    def notify(self, title: str, body: str) -> None:
        self.run(["herdr", "notification", "show", title, "--body", body, "--sound", "request"], 30)


def main_sha(run: Run = _run) -> str:
    rc, out = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], 60)
    return out.split()[0] if rc == 0 and out.strip() else ""


def fingerprint(run: Run = _run) -> str | None:
    """Outward state of the project; None when a probe failed (never counts as a change)."""
    sha = main_sha(run)
    rc, prs = run(["gh", "pr", "list", "--json", "number,headRefOid"], 60)
    if not sha or rc:
        return None
    manifests = sorted(
        f"{p}:{p.stat().st_mtime_ns}" for p in (ROOT / ".agent-runs").glob("*/round.json")
    )
    return json.dumps([sha, sorted(prs.split()), manifests])


def newest_activity(session: str, floor: float, *, runner: str = "claude") -> float:
    if runner == "agy":
        if not session:
            return floor
        sys_dir = AGY_BRAIN / session / ".system_generated"
        paths = list((sys_dir / "logs").glob("*.jsonl")) if (sys_dir / "logs").is_dir() else []
        sub_dir = sys_dir / "subagents"
        if sub_dir.is_dir():
            for meta in sub_dir.glob("*.json"):
                sub_logs = AGY_BRAIN / meta.stem / ".system_generated" / "logs"
                if sub_logs.is_dir():
                    paths.extend(sub_logs.glob("*.jsonl"))
        return max([floor, *(p.stat().st_mtime for p in paths if p.exists())])
    base = PROJECT_LOGS
    paths = [base / f"{session}.jsonl", *(base / session / "subagents").glob("**/*.jsonl")]
    return max([floor, *(p.stat().st_mtime for p in paths if p.exists())])


def read_sentinel(round_no: int) -> dict[str, Any] | None:
    data = _load(STATE / "complete.json")
    return data if data and data.get("round") == round_no else None


class Supervisor:
    def __init__(
        self,
        cfg: Config,
        extra: Sequence[str],
        herdr: Herdr | None = None,
        prompt: str = ROUND_PROMPT,
        trial: bool = False,
    ) -> None:
        self.prompt = prompt
        self.trial = trial  # a --prompt-file trial
        perm = PERMISSION_ARGS if cfg.runner == "claude" else permission_args(CONFIG, cfg.runner)
        self.cfg, self.extra = cfg, (*perm, *extra)
        self.herdr = herdr or Herdr(runner=cfg.runner)
        self.t = Tracker()
        self.tab = ""
        self.session = ""
        self.print_last = ""
        self.fp: str | None = None
        self.fp_at = 0.0

    def pin_model(self) -> None:
        """Settle the models before anything starts; never the CLI's own default."""
        strong = self.cfg.strong_model
        self.cfg, self.extra = settle_models(self.cfg, self.extra)
        if strong and self.cfg.strong_model != strong:
            log(f"strong model {strong} is not in the table; using {self.cfg.strong_model}")

    def audit_models(self, now: float) -> None:
        """After a round: one dashboard issue when a loop session ran on a model no role lists.

        Covers the time since the previous audit, so lanes that ran between two rounds count too.
        """
        path = STATE / "models_audit.json"
        since = float((_load(path) or {}).get("at") or self.t.started)
        try:
            table = loop_models.parse_table(CONFIG)
            found = loop_models.audit(
                table, since, lanes=loop_models.seen_lanes(path, ROOT), root=ROOT, session=self.session
            )
        except Exception as exc:  # noqa: BLE001 - a check after the fact must not stop the loop
            log(f"model audit failed: {exc!r}")
            return
        _dump(path, {"at": now})
        # D-128: a stuck round was started on the strong model; its subagents were not
        if round_kind(self.t) == "stuck":
            found = [row for row in found if row[:2] != (self.cfg.strong_model, "planner")]
        if found:
            detail = ", ".join(f"{model} x{count} in {where}" for model, where, count in found)
            log(f"round {self.t.round}: models outside the table: {detail}")
            news("issue", f"Models outside the table: {detail}"[:NOTE_MAX], "models")

    def preflight(self, *, allow_other: bool) -> None:
        if os.environ.get("HERDR_ENV") != "1":
            sys.exit("refusing: not inside a Herdr pane")
        if not os.environ.get("HERDR_WORKSPACE_ID"):
            sys.exit("refusing: HERDR_WORKSPACE_ID unset; planner tabs must open in this workspace")
        if (STATE / "HALT").exists():
            sys.exit(f"refusing: {STATE / 'HALT'} exists; see `status`, then `clear-halt`")
        others = [
            a.get("name") or a.get("pane_id")
            for a in self.herdr.agents()
            if a.get("agent") in RUNNERS
            and a.get("cwd") == str(ROOT)
            and a.get("name") != AGENT
            and a.get("pane_id") != os.environ.get("HERDR_PANE_ID")
            and a.get("agent_status") == "working"
        ]
        if others and not allow_other:
            sys.exit(f"refusing: other agent sessions are working in {ROOT}: {others}")

    def begin_round(self, round_no: int, seen: str = "") -> None:
        """Start a round; ``seen`` is main as step() found it when the last round ended."""
        (STATE / "complete.json").unlink(missing_ok=True)
        self.session = str(uuid.uuid4())
        self.tab, pane = self.herdr.new_tab()
        now = time.time()
        # A failed look-up keeps the last known main: an empty one would look like an advance later.
        sha = main_sha(self.herdr.run) or seen or self.t.main_at_start
        # Main may have moved since after_round looked (a wait between rounds): then the strong round
        # is free again, unless it is this one.
        moved = bool(self.t.main_at_start) and sha != self.t.main_at_start
        self.t.strong_used = self.t.stuck or (self.t.strong_used and not moved)
        _dump(
            STATE / "current.json",
            {"round": round_no, "session": self.session, "tab": self.tab, "started": now,
             "main_at_start": sha, "runner": self.cfg.runner,
             **{key: getattr(self.t, key) for key in KIND_FLAGS}},
        )  # fmt: skip
        keep = dataclasses.asdict(self.t)
        keep.update(
            round=round_no, started=now, last_progress=now, last_nudge=0.0, nudges=0,
            blocked_since=None, done_since=None, limited_since=None, main_at_start=sha,
            limit_until=None, limit_resumed=None, limit_nudged=False,
            limit_first_seen={}, had_limit=False, paused_s=0.0,
            limit_bound_only=False, bound_paused_s=0.0, limit_news_at=None,
            limit_stated=False, undelivered=0,
        )  # fmt: skip
        self.t = Tracker(**keep)
        time.sleep(2)  # the new tab's shell must reach its prompt
        kind = round_kind(self.t)
        if kind == "stuck":
            log(f"round {round_no}: strong model {self.cfg.strong_model}, diagnosis failed: {self.t.diagnose_reason}")
        try:
            self.herdr.start(pane, self.session, round_no, [*self.extra, *model_args(kind, self.cfg)])
        except RuntimeError as exc:
            if kind != "stuck":
                raise
            log(f"round {round_no}: strong-model launch failed, falling back to default: {exc}")
            self.herdr.start(pane, self.session, round_no, [*self.extra, *model_args("normal", self.cfg)])
        if self.cfg.runner == "agy":
            live = self.herdr.agent()
            conv = ((live or {}).get("agent_session") or {}).get("value") if isinstance(live, dict) else None
            if isinstance(conv, str) and conv:
                self.session = conv
                cur = _load(STATE / "current.json")
                if cur is not None:
                    cur["session"] = conv
                    _dump(STATE / "current.json", cur)
        text = round_prompt(self.prompt, round_no, self.cfg)
        if self.cfg.runner == "agy" and not self.trial:
            text = AGY_RUNNER_PROMPT.format(
                lane_prefix=LANE_PREFIX, strong_model=self.cfg.strong_model
            ) + text
        if kind in ("diagnose", "stuck"):
            text = DIAGNOSE_PROMPT.format(reason=self.t.diagnose_reason, script=SELF) + text
        if kind == "stuck":
            text = STUCK_PROMPT + text
        rc, out = self.herdr.prompt(text)
        if rc:
            raise RuntimeError(f"round prompt refused: {out[:300]}")
        news("round", f"Round {round_no} started")
        log(f"round {round_no} started session={self.session} tab={self.tab} main={sha[:8]}")

    def adopt(self) -> bool:
        """A restarted supervisor resumes the live round instead of duplicating it."""
        cur = _load(STATE / "current.json")
        agent = self.herdr.agent()
        # Between rounds the next round goes on from the stored number, and the strong round stays
        # spent until main has moved (D-128; begin_round compares). There a file that does not say
        # counts as spent; no file, as no round yet. A live round adopted below from a file in the
        # old format, without the flag, counts as not spent.
        known = cur or {}
        stored = known.get("round")
        self.t.round = stored if type(stored) is int else 0
        self.t.strong_used = bool(known.get("strong_used", (STATE / "current.json").exists()))
        self.t.main_at_start = known.get("main_at_start") or ""
        if not cur:
            return False
        if agent and agent.get("cwd") not in (None, str(ROOT)):
            sys.exit(f"refusing: agent {AGENT} belongs to {agent.get('cwd')}; set [supervisor] name")
        cur_runner = cur.get("runner", "claude")
        if cur_runner != self.cfg.runner:
            if agent is not None:
                sys.exit(
                    f"refusing: live {cur_runner} agent {AGENT} still exists; "
                    f"stop it before switching to {self.cfg.runner}"
                )
            log(f"not adopting round {self.t.round}: runner {cur_runner} != {self.cfg.runner}")
            return False
        if agent is None and not cur.get("usage_limit", {}).get("had_limit"):
            return False
        self.session, self.tab = cur["session"], cur["tab"]
        now = time.time()
        self.t = Tracker(round=cur["round"], started=cur["started"], last_progress=now,
                         main_at_start=cur.get("main_at_start", ""),
                         **{key: bool(cur.get(key)) for key in KIND_FLAGS})  # fmt: skip
        for key, value in cur.get("usage_limit", {}).items():
            if key in ("limited_since", "limit_until", "limit_resumed", "had_limit", "paused_s",
                       "limit_nudged", "limit_first_seen", "limited_recycle", "last_nudge",
                       "limit_bound_only", "bound_paused_s", "limit_news_at", "limit_stated"):
                setattr(self.t, key, value)
        log(f"adopted round {cur['round']} session={self.session}")
        return True

    def end_session(self) -> None:
        """Exit gracefully so the transcript flushes; then close only the tab we created."""
        if self.herdr.agent() is not None:
            self.herdr.keys("esc")
            time.sleep(3)
            self.herdr.prompt("/exit")
            deadline = time.time() + 60
            while time.time() < deadline and self.herdr.agent() is not None:
                time.sleep(3)
        if self.tab:
            self.herdr.close_tab(self.tab)

    def observe(self, now: float) -> Observation:
        agent = self.herdr.agent()
        status = agent.get("agent_status") if agent else None
        if self.cfg.runner == "agy" and isinstance(agent, dict):
            conv = (agent.get("agent_session") or {}).get("value")
            if isinstance(conv, str) and conv and conv != self.session:
                self.session = conv
                cur = _load(STATE / "current.json")
                if cur is not None:
                    cur["session"] = conv
                    _dump(STATE / "current.json", cur)
        activity = newest_activity(self.session, self.t.started, runner=self.cfg.runner)
        notice = limit_notice(self.herdr.screen()) if status is not None else None
        first_seen = self.t.limit_first_seen.setdefault(notice, now) if notice else now
        limited, until = _parse_limit_reset(notice, first_seen) if notice else (False, None)
        return Observation(
            now=now,
            status=status,
            sentinel=read_sentinel(self.t.round),
            activity=activity,
            limited=limited and now - activity >= self.cfg.poll_s * 5,
            limit_visible=limited,
            limit_until=until,
            stop_now=(STATE / "STOP").exists(),
            stop_after_round=stop_requested(),
        )

    def refresh_progress(self, now: float) -> None:
        if now - self.fp_at < self.cfg.fingerprint_s:
            return
        self.fp_at = now
        loop_models.track_lanes(STATE / "models_audit.json", ROOT)  # before a cleanup removes them
        new = fingerprint(self.herdr.run)
        if new is None:
            return
        if self.fp is not None and new != self.fp:
            self.t.last_progress, self.t.nudges, self.t.undelivered = now, 0, 0
            log("outward progress")
        self.fp = new

    def halt(self, reason: str) -> None:
        _dump(STATE / "HALT", {"reason": reason, "round": self.t.round, "at": time.time()})
        log(f"HALT: {reason}")
        news("halt", reason)
        self.herdr.notify(f"Round loop {NAMES['slug']} halted", reason[:200])

    def wait_until(self, route: Action) -> bool:
        """Wait for a named cause to clear, obeying the stop controls; False = halted.

        Ends early when ``wake_signal`` changes (a lane result file, lane agent status, PR head or main),
        probed every ``fingerprint_s``; a failed probe never ends the wait (D-017)."""
        until = route.until or time.time()
        mins = max(0, int((until - time.time()) // 60))
        log(f"wait {mins} min for {route.cause}: {route.reason}")
        then = "diagnosing again" if self.t.diagnosing else "the next round"
        news("watchdog", f"Waiting {mins} min for {route.cause}, then {then}"[:NOTE_MAX])
        start_signal, next_probe = self.wake_signal(), time.time() + self.cfg.fingerprint_s
        while time.time() < until:
            if (STATE / "STOP").exists():
                self.halt("operator stop")
                return False
            if stop_requested():
                self.halt("operator stop after round")
                return False
            if time.time() >= next_probe:
                now_signal = self.wake_signal()
                next_probe = time.time() + self.cfg.fingerprint_s
                if start_signal is None:
                    start_signal = now_signal
                elif now_signal is not None and now_signal != start_signal:
                    log(f"wait ended early: a lane, PR or main changed ({route.cause})")
                    news("watchdog", f"Wait ended early: a lane reported or work moved; now {then}")
                    return True
            time.sleep(min(self.cfg.poll_s, max(0.0, until - time.time())))
        return True

    def wake_signal(self) -> str | None:
        """What ends a wait early: lane results (``results/*`` and the ``incoming/*.json`` lanes
        report to; never ``.tmp`` files or lane logs), lane agents' Herdr status, PR heads and main.

        None when a probe fails; that never counts as a change."""
        outward = fingerprint(self.herdr.run)
        if outward is None:
            return None
        try:
            runs = ROOT / ".agent-runs"
            results = sorted(
                f"{p}:{p.stat().st_mtime_ns}"
                for p in [*runs.glob("*/results/*"), *runs.glob("*/incoming/*.json")]
                if not p.name.endswith(".tmp")
            )
            lanes = sorted(
                f"{a.get('name')}:{a.get('agent_status')}"
                for a in self.herdr.agents()
                if str(a.get("name", "")).startswith(LANE_PREFIX)
            )
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            return None  # a probe error is never a change
        return json.dumps([outward, results, lanes])

    def step(self) -> bool:
        """One poll; False ends the supervisor."""
        now = time.time()
        self.refresh_progress(now)
        waiting = self.t.limited_since is not None
        observation = self.observe(now)
        action = decide(self.cfg, self.t, observation)
        last_news = (self.t.limit_news_at if self.t.limit_news_at is not None
                     else self.t.limited_since)
        if self.t.limited_since is not None and (
                not waiting or (self.t.limit_until - self.t.limited_since > 8 * 86400
                                and now - last_news >= 86400)):
            end = datetime.datetime.fromtimestamp(self.t.limit_until, datetime.timezone.utc)
            news("watchdog", f"Planner quota: waiting until {end:%Y-%m-%d %H:%M:%S UTC}")
            self.t.limit_news_at = now
        elif waiting and self.t.limited_since is None:
            cause = ("round completed" if observation.sentinel is not None else
                     "planner active again" if not self.t.had_limit else
                     "wait bound expired, no future reset time known" if self.t.limit_bound_only
                     else "reset reached")
            news("watchdog", f"Planner quota: wait ended; {cause}")
        cur = _load(STATE / "current.json")
        if cur is not None:
            cur["usage_limit"] = {key: getattr(self.t, key) for key in (
                "limited_since", "limit_until", "limit_resumed", "had_limit", "paused_s",
                "limit_nudged", "limit_first_seen", "limited_recycle", "last_nudge",
                "limit_bound_only", "bound_paused_s", "limit_news_at", "limit_stated")}
            _dump(STATE / "current.json", cur)
        if action.kind != "wait" or action.reason != self.print_last:
            log(f"round {self.t.round}: {action.kind} {action.reason}")
            self.print_last = action.reason
        minutes = int((now - self.t.last_progress) // 60)
        if action.kind == "nudge_limit":
            if self.cfg.runner == "agy" and observation.status != "working":
                self.herdr.keys("esc")  # agy's quota chooser is open, and Herdr refuses a prompt then
                time.sleep(2)
            self.herdr.prompt("Supervisor: the usage-limit wait has ended. Continue this round.")
        elif action.kind in ("nudge_silent", "nudge_progress"):
            quiet = int((now - newest_activity(self.session, self.t.started, runner=self.cfg.runner)) // 60)
            text = SILENT_NUDGE if action.kind == "nudge_silent" else PROGRESS_NUDGE
            rc, out = self.herdr.prompt(text.format(minutes=quiet or minutes, round=self.t.round))
            if rc:  # not delivered is not the same as not answered: it spends no nudge
                self.t.undelivered += 1
                log(f"round {self.t.round}: nudge not delivered: {out[:200]}")
                news("watchdog", "A nudge did not reach the planner")
            else:
                self.t.nudges, self.t.undelivered = self.t.nudges + 1, 0
                news("watchdog", f"Nudged the planner: {action.kind.removeprefix('nudge_')}")
            self.t.last_nudge = now
        elif action.kind == "deny":
            self.herdr.notify(f"Round loop {NAMES['slug']}: dialog timed out", f"round {self.t.round}")
            news("watchdog", "An unanswered approval dialog was refused")
            self.herdr.keys("esc")
            time.sleep(2)
            self.herdr.prompt(DENIED_NUDGE)
            self.t.last_nudge = now
        elif action.kind == "halt":
            self.halt(action.reason)
            return False
        elif action.kind in ("next", "recycle", "halt_requested", "wait_requested"):
            if action.kind == "recycle":
                news("watchdog", f"Replaced the planner session: {action.reason}")
            self.end_session()
            self.audit_models(now)
            sha = main_sha(self.herdr.run)
            breaker = after_round(self.cfg, self.t, recycled=action.kind == "recycle", main_sha=sha)
            route = between_rounds(self.cfg, self.t, action, breaker)
            if route.kind == "halt":
                self.halt(route.reason)
                return False
            if stop_requested():
                self.halt("operator stop after round")
                return False
            if route.kind == "diagnose":
                news("watchdog", f"Next round diagnoses and reconciles: {route.reason}"[:NOTE_MAX])
            if route.kind == "wait" and not self.wait_until(route):
                return False
            time.sleep(self.cfg.gap_s)
            self.begin_round(self.t.round + 1, sha)
        return True

    def run(self, *, allow_other: bool) -> None:
        self.pin_model()
        self.preflight(allow_other=allow_other)
        STATE.mkdir(parents=True, exist_ok=True)
        with (STATE / "lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                sys.exit("refusing: another supervisor holds the lock")
            if not self.adopt():
                self.begin_round(self.t.round + 1)
            while True:
                try:
                    if not self.step():
                        return
                except Exception as exc:  # a probe hiccup must not orphan the round
                    log(f"tick error: {exc!r}")
                time.sleep(self.cfg.poll_s)


def stop_requested(now: float | None = None) -> bool:
    if (STATE / "STOP_AFTER_ROUND").exists():
        return True
    deadline = _load(STATE / "deadline.json")
    return deadline is not None and (now or time.time()) >= deadline["at"]


def parse_duration(text: str) -> int:
    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?", text)
    if not match or not text:
        raise ValueError(f"not a duration like 8h or 90m: {text}")
    return int(match[1] or 0) * 3600 + int(match[2] or 0) * 60


def set_deadline(duration: str) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    _dump(STATE / "deadline.json", {"at": time.time() + parse_duration(duration)})


def news(kind: str, text: str, ref: str = "") -> None:
    cur = _load(STATE / "current.json") or {}
    entry = {"at": time.time(), "round": cur.get("round"), "kind": kind, "text": text, "ref": ref}
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "news.jsonl").open("a") as fh:
        fh.write(json.dumps(entry) + "\n")


def read_news() -> list[dict[str, Any]]:
    try:
        lines = (STATE / "news.jsonl").read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        with contextlib.suppress(ValueError):
            out.append(json.loads(line))
    return out


def note(kind: str | None, text: str, ref: str, close: str) -> int:
    """The orchestrator's channel to the dashboard; refuses anything that is not a TL;DR."""
    if close:
        news("closed", "", close)
        return 0
    if not kind or not text:
        print("note needs --kind and --text, or --close", file=sys.stderr)
        return 2
    if len(text) > NOTE_MAX:
        print(f"{len(text)} characters; shorten to {NOTE_MAX}, link the rest", file=sys.stderr)
        return 2
    if kind == "open" and not ref:
        print("--kind open needs --ref, so it can be closed later", file=sys.stderr)
        return 2
    news(kind, text, ref)
    return 0


def _age(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


def _supervisor_alive() -> bool:
    try:
        with (STATE / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    return False


def open_items(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    items: dict[str, dict[str, Any]] = {}
    for event in events:
        if event["kind"] == "open":
            items[event["ref"]] = event
        elif event["kind"] == "closed":
            items.pop(event["ref"], None)
    return list(items.values())


def phase_of(*, halt: dict[str, Any] | None, alive: bool, stopping: bool) -> tuple[str, str]:
    if halt:
        return "HALTED", str(halt.get("reason", ""))
    if not alive:
        return "SUPERVISOR DOWN", "nothing is guarding the round"
    return ("STOPPING", "after this round") if stopping else ("RUNNING", "")


def _paint(text: str, code: str) -> str:
    return f"\x1b[{code}m{text}\x1b[0m"


def _entry(event: dict[str, Any], now: float, width: int) -> list[str]:
    icon, code = ICONS[event["kind"]]
    head = f"{_age(now - event['at']):>6}  r{event.get('round') or '-':<3} "
    text = event["text"] + (f"  [{event['ref']}]" if event.get("ref") else "")
    body = textwrap.wrap(text, max(width - len(head) - 3, 20)) or [""]
    first = _paint(head, "2") + _paint(icon, code) + "  " + body[0]
    return [first, *(" " * (len(head) + 3) + line for line in body[1:])]


def render(view: dict[str, Any], width: int, rows: int, offset: int) -> list[str]:
    """Fixed status at the top; the news below scrolls. Pure, so it is testable."""
    now, events = view["now"], view["news"]
    phase, detail = view["phase"]
    code = {"RUNNING": "1;32", "STOPPING": "1;33"}.get(phase, "1;31")
    facts = [
        f"round {view['round'] or '-'}",
        _age(now - view["started"]) if view["started"] else "",
    ]
    if view.get("limit_until") is not None:
        end = datetime.datetime.fromtimestamp(view["limit_until"], datetime.timezone.utc)
        facts.append(f"Planner quota: waiting until {end:%Y-%m-%d %H:%M:%S UTC}")
    stage = next((e["text"] for e in reversed(events) if e["kind"] == "stage"), "")
    if stage:
        facts.append(stage)
    if view["deadline"]:
        left = view["deadline"] - now
        facts.append(f"time limit in {_age(left)}" if left > 0 else "time limit reached")
    top = [
        _paint(f" {phase} ", code + ";7") + "  " + "  ·  ".join(f for f in facts if f),
    ]
    if detail:
        top.append(_paint(detail, "2"))
    rule = _paint("─" * width, "2")
    opens = open_items(events)
    top += [rule, _paint(f"OWED BY YOU ({len(opens)})", "1;35")]
    top += [line for item in opens[-5:] for line in _entry(item, now, width)] or [
        _paint("none", "2")
    ]
    lanes = "   ".join(f"{name} {state}" for name, state in view["lanes"]) or "none"
    top += [rule, _paint("LANES ", "1") + _paint("(agent state, not lane state)", "2")]
    top += textwrap.wrap(lanes, width) or []
    top += [rule, _paint("NEWS ", "1") + _paint("newest first", "2")]
    feed = [
        line
        for event in reversed(events)
        if event["kind"] in FEED_KINDS
        for line in _entry(event, now, width)
    ]
    room = max(rows - len(top) - 1, 3)
    offset = min(offset, max(len(feed) - room, 0))
    shown = feed[offset : offset + room]
    keys = (
        f"j/k scroll ({offset + len(shown)}/{len(feed)})   s stop after round on/off   q quit view"
    )
    return [*top, *shown, *[""] * (room - len(shown)), _paint(keys, "2")]


def gather_view(herdr: Herdr) -> dict[str, Any]:
    cur = _load(STATE / "current.json") or {}
    try:
        lanes = [
            (a["name"], a.get("agent_status", "?"))
            for a in herdr.agents()
            if str(a.get("name", "")).startswith(LANE_PREFIX)
        ]
    except (RuntimeError, ValueError):
        lanes = []
    halt = _load(STATE / "HALT")
    return {
        "now": time.time(),
        "phase": phase_of(halt=halt, alive=_supervisor_alive(), stopping=stop_requested()),
        "round": cur.get("round"),
        "started": cur.get("started"),
        "limit_until": (cur.get("usage_limit", {}).get("limit_until")
                        if cur.get("usage_limit", {}).get("limited_since") is not None else None),
        "deadline": (_load(STATE / "deadline.json") or {}).get("at"),
        "lanes": lanes,
        "news": read_news(),
    }


def watch(refresh_s: float = 3.0) -> int:
    """The operator's dashboard; closing it never affects the loop."""
    herdr, offset, fd = Herdr(), 0, sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    sys.stdout.write("\x1b[?1049h\x1b[?25l")
    try:
        while True:
            size = shutil.get_terminal_size()
            lines = render(gather_view(herdr), size.columns, size.lines, offset)
            sys.stdout.write("\x1b[H\x1b[J" + "\n".join(lines))
            sys.stdout.flush()
            if not select.select([fd], [], [], refresh_s)[0]:
                continue
            key = os.read(fd, 1).decode(errors="ignore")
            if key == "q":
                return 0
            if key == "j":
                offset += 3
            elif key == "k":
                offset = max(offset - 3, 0)
            elif key == "s":
                flag = STATE / "STOP_AFTER_ROUND"
                if flag.exists():
                    flag.unlink()
                else:
                    STATE.mkdir(parents=True, exist_ok=True)
                    flag.touch()
    finally:
        sys.stdout.write("\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def up(run_args: Sequence[str], herdr: Herdr | None = None) -> int:
    """One command: a round-loop tab with the supervisor on top and the dashboard below."""
    herdr = herdr or Herdr()
    me = f"python3 {SELF}"
    made = herdr._json(
        "tab", "create", *own_workspace(), "--cwd", str(ROOT), "--label", NAMES["loop_tab"],
        "--no-focus",
        "--env", f"ROUND_SUPERVISOR_ROOT={ROOT}",
    )  # fmt: skip
    top = made["root_pane"]["pane_id"]
    split = herdr._json(
        "pane", "split", top, "--direction", "down", "--ratio", "0.25", "--cwd", str(ROOT),
        "--env", f"ROUND_SUPERVISOR_ROOT={ROOT}", "--no-focus",
    )  # fmt: skip
    time.sleep(2)  # both shells must reach their prompts
    herdr.run(["herdr", "pane", "run", top, " ".join([me, "run", *run_args])], 30)
    herdr.run(["herdr", "pane", "run", split["pane"]["pane_id"], f"{me} watch"], 30)
    print(f"started in tab {made['tab']['tab_id']}")
    return 0


GQ = "/work/gpuqueue/bin/gq"
CARDS = {"c0": "1", "c2": "0"}  # llama-swap's card name -> the GPU number gq uses
LEASE_RE = re.compile(
    r"^  \S+  (?:granted|queued)\s+(?P<holder>[^/\n]+)/\S+\s+(?P<claims>\S.*?)\s+"
    r"(?:until |#[\d?]+ in queue).*(?:\n {14}note: (?P<note>.*))?", re.M)


def empty_cards(text: str, worktrees: set[str]) -> list[str]:
    """Cards with no granted or queued lease of this project in a `gq status` text.

    A lease is ours when its note begins with the project's name, or its holder (gq takes the
    checkout's directory name) is the project or one of its worktrees. A lease on a 3090 that names
    no card fills one card that has nothing else, as the text does not say which it gets.
    Raises ValueError when the text cannot be read.
    """
    head = re.search(r"^Leases(?: \((\d+) active\):|: none active)$", text, re.M)
    leases = list(LEASE_RE.finditer(text, head.end())) if head else []
    if not head or len(leases) != int(head[1] or 0):
        raise ValueError("the leases in `gq status` could not be read")
    slug, taken, floating = NAMES["slug"], set(), 0
    for lease in leases:
        if not (re.match(rf"{re.escape(slug)}\b", lease["note"] or "", re.I)
                or lease["holder"] in {slug, *worktrees}):
            continue
        claims = lease["claims"]
        named = {card for card, gpu in CARDS.items()
                 if re.search(rf"(?:llm=|->){card}\.|gpu\.3090#{gpu}\b", claims)}
        if re.search(r"gpu\.3090:2\b", claims):
            named = set(CARDS)
        taken |= named
        floating += not named and bool(re.search(r"llm=|gpu\.3090\b", claims))
    return [card for card in CARDS if card not in taken][floating:]


def check_queue(reason: str, run: Run) -> int:
    """D-102: 0 when the round may end, else the exit code. A broken broker never stops the loop."""
    try:
        rc, out = run([GQ, "status"], 30)
        _, trees = run(["git", "worktree", "list", "--porcelain"], 30)
        if rc:
            raise ValueError(out.strip() or f"gq exited with {rc}")
        empty = empty_cards(out, {Path(p).name for p in re.findall(r"^worktree (.+)$", trees, re.M)})
        current = (_load(STATE / "current.json") or {}).get("round")
        posted = {e.get("text") for e in read_news()
                  if e.get("kind") == "issue" and e.get("round") == current}
    except Exception as exc:  # whatever cannot be read, the round must be able to end
        print(f"warning: queue not checked (D-102): {type(exc).__name__}: {exc}", file=sys.stderr)
        return 0
    reason = " ".join(reason.split())
    notes = [f"Queue empty on {card}: {reason or 'no job of ours is queued or running there.'}"
             for card in empty]
    if any(len(text) > NOTE_MAX for text in notes):
        room = NOTE_MAX - len("Queue empty on c0: ")
        print(f"--queue-empty-reason is too long; shorten it to {room} characters", file=sys.stderr)
        return 2
    for text in notes:
        if text not in posted:
            news("issue", text, "D-102")
    if not empty or reason:
        return 0
    print(
        f"queue empty: no {NAMES['slug']} lease is queued or granted on {' or '.join(empty)} (D-102). "
        f"Queue a frozen run there ({GQ} run -c llm=<model> or gpu.3090:1, plain names that gq places "
        "on a free card (D-196); begin its note with "
        f"\"{NAMES['slug']}\") and run complete again. If nothing frozen can run, add "
        '--queue-empty-reason "<why>"; it is posted as an issue.', file=sys.stderr)
    return 1


def _post_cloud_usage(cur: dict[str, Any], outcome: str, at: float) -> bool:
    """Fire-and-forget POST to gq.db:cloud_usage when supervisor.usage_url is set (D-212)."""
    sup = project_config(ROOT).get("supervisor") or {}
    url = str(sup.get("usage_url") or "").strip()
    if not url:
        return False
    dur_s = round(max(0.0, at - float(cur.get("started") or at)), 1)
    body = json.dumps({
        "ts": at,
        "project": NAMES["slug"],
        "provider": str(cur.get("runner") or sup.get("runner") or "agy"),
        "sku": str(sup.get("default_model") or "round"),
        "units": dur_s,
        "unit": "round_s",
        "cost": 0.0,
        "currency": "USD",
        "note": f"round {cur.get('round')} ({outcome})",
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2):
            return True
    except Exception:
        return False


def complete(
    outcome: str, reason: str, run: Run = _run, *, cause: str = "", until: str = "",
    queue_empty_reason: str = "",
) -> int:
    """Called by the orchestrator as its last action; refuses an unfinished handoff."""
    cur = _load(STATE / "current.json")
    if cur is None:
        print("no supervised round is open", file=sys.stderr)
        return 2
    handoff = ROOT / "HANDOFF.md"
    if not handoff.exists() or handoff.stat().st_mtime < cur["started"]:
        print("HANDOFF.md was not written this round; run handoff first", file=sys.stderr)
        return 1
    rc, out = run(
        [sys.executable, str(SELF.parent / "round.py"), "check-handoff", str(handoff)], 120
    )
    if rc:
        print(f"HANDOFF.md is invalid:\n{out}", file=sys.stderr)
        return 1
    if outcome == "halt" and not (cause and reason):
        print("--outcome halt needs --cause and --reason", file=sys.stderr)
        return 2
    if outcome == "wait" and not (cause and reason):
        print("--outcome wait needs --cause and --reason", file=sys.stderr)
        return 2
    payload = {"round": cur["round"], "outcome": outcome, "reason": reason, "at": time.time()}
    if cause:
        payload["cause"] = cause
    if until:
        try:
            stamp = datetime.datetime.fromisoformat(until.replace("Z", "+00:00"))
        except ValueError:
            print(f"--until is not an ISO time: {until!r}", file=sys.stderr)
            return 2
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=datetime.timezone.utc)
        payload["until"] = stamp.timestamp()
    if outcome != "halt" and (refused := check_queue(queue_empty_reason, run)):
        return refused
    _dump(STATE / "complete.json", payload)
    _post_cloud_usage(cur, outcome, payload["at"])
    news("round", f"Round {cur['round']} complete" + (f": halt, {reason}" if reason else ""))
    print(f"round {cur['round']} recorded complete ({outcome}); end your turn")
    return 0


def status() -> int:
    print("names:", NAMES)
    print("current:", _load(STATE / "current.json"))
    print("complete:", _load(STATE / "complete.json"))
    print("halt:", _load(STATE / "HALT"))
    for flag in ("STOP", "STOP_AFTER_ROUND"):
        print(f"{flag}:", (STATE / flag).exists())
    return 0


def dry_run(cfg: Config, extra: Sequence[str]) -> int:
    """Show the policy and the read-only preconditions; start and change nothing. Refuses the model
    settings that `run` refuses, without the note in the news; the other preconditions it only shows."""
    try:
        pinned, flags = pinned_models(cfg, extra)
    except loop_models.ModelError as exc:
        sys.exit(f"refusing: {exc}")
    logs_dir = PROJECT_LOGS if cfg.runner == "claude" else AGY_BRAIN
    print(f"root={ROOT}\nstate={STATE}\nrunner={cfg.runner}\ntranscripts={logs_dir} exists={logs_dir.is_dir()}")
    print(f"config={dataclasses.asdict(cfg)}")
    print(f"agent args={permission_args(CONFIG, cfg.runner)}")
    print(f"pinned: {(pinned, flags)}")
    agents = Herdr(runner=cfg.runner).agents()
    print("named agents:", [a.get("name") for a in agents if a.get("name")])
    holder = next((a for a in agents if a.get("name") == AGENT), None)
    print(f"names={NAMES}")
    print(f"name {AGENT} in use:", holder is not None, f"(cwd {holder.get('cwd')})" if holder else "")
    print("HALT present:", (STATE / "HALT").exists())
    print("fingerprint ok:", fingerprint() is not None)
    first = round_prompt(ROUND_PROMPT, 1, pinned)
    if cfg.runner == "agy":
        first = AGY_RUNNER_PROMPT.format(lane_prefix=LANE_PREFIX, strong_model=pinned.strong_model) + first
    print("first prompt:\n" + first)
    return 0


def config_from(project: dict[str, Any], *, runner_override: str | None = None) -> Config:
    """Config defaults, with `[supervisor]` `runner`, `strong_model` and `default_model` from
    .agent/config.toml. A model named for one runner is not used under an override to another. No
    strong model is assumed here: an empty one is settled from the table by pinned_models."""
    supervisor = supervisor_section(project)
    cfg_runner = supervisor.get("runner", "claude")
    raw_runner = runner_override if runner_override is not None else cfg_runner
    if isinstance(raw_runner, str) and raw_runner in RUNNERS:
        runner = raw_runner
    else:
        warn_once(f"[supervisor] runner must be one of {RUNNERS}, got {raw_runner!r}; using claude")
        runner = "claude"
    models = {"strong_model": "", "default_model": DEFAULT_MODEL[runner]}
    for key in models:
        if key in supervisor and (runner_override is None or runner_override == cfg_runner):
            val = supervisor[key]
            if isinstance(val, str) and val.strip():
                models[key] = val.strip()
            else:
                warn_once(f"[supervisor] {key} must be a non-blank string, got {val!r}; using default")
    return Config(runner=runner, **models)


def with_overrides(cfg: Config, pairs: Sequence[str]) -> Config:
    """Apply KEY=INT overrides (shortened timers for a trial); unknown keys are an error."""
    changes = {key: int(value) for key, _, value in (pair.partition("=") for pair in pairs)}
    return dataclasses.replace(cfg, **changes)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--dry-run", action="store_true")
    run_p.add_argument("--allow-other", action="store_true")
    run_p.add_argument("--runner", choices=RUNNERS, default=None)
    run_p.add_argument("--claude-arg", "--agent-arg", dest="claude_arg", action="append", default=[])
    run_p.add_argument("--prompt-file", type=Path, help="trial only: replaces the round prompt")
    run_p.add_argument("--set", action="append", default=[], metavar="KEY=SECONDS")
    for name in ("status", "stop-after-round", "stop", "clear-halt", "watch"):
        sub.add_parser(name)
    sub.add_parser("stop-in").add_argument("duration")
    up_p = sub.add_parser("up")
    up_p.add_argument("--for", dest="limit", help="finish the current round, then stop: 8h, 90m")
    up_p.add_argument("--prompt-file")
    up_p.add_argument("--allow-other", action="store_true")
    up_p.add_argument("--runner", choices=RUNNERS, default=None)
    up_p.add_argument("--set", action="append", default=[], metavar="KEY=SECONDS")
    note_p = sub.add_parser("note")
    note_p.add_argument("--kind", choices=(*FEED_KINDS[:4], "stage"))
    note_p.add_argument("--text", default="")
    note_p.add_argument("--ref", default="")
    note_p.add_argument("--close", default="")
    done_p = sub.add_parser("complete")
    done_p.add_argument("--outcome", choices=("continue", "wait", "halt"), required=True)
    done_p.add_argument("--reason", default="")
    done_p.add_argument("--cause", default="", help="short cause code, e.g. executor-limit")
    done_p.add_argument("--until", default="", help="wait: ISO time the cause clears")
    done_p.add_argument("--queue-empty-reason", default="",
                        help="why nothing frozen can run on a card without a job of ours (D-102)")
    args = parser.parse_args(argv)

    if args.cmd == "note":
        return note(args.kind, args.text, args.ref, args.close)
    if args.cmd == "watch":
        return watch()
    if args.cmd == "stop-in":
        set_deadline(args.duration)
        return 0
    if args.cmd == "up":
        settle_models(config_from(project_config(ROOT), runner_override=args.runner), ())
        if args.limit:
            set_deadline(args.limit)
        extra = [f"--set={item}" for item in args.set]
        extra += ["--allow-other"] if args.allow_other else []
        extra += [f"--runner={args.runner}"] if args.runner else []
        return up([*extra, *([f"--prompt-file={args.prompt_file}"] if args.prompt_file else [])])
    cfg = config_from(project_config(ROOT), runner_override=getattr(args, "runner", None))  # ROOT at call time, not import time
    if args.cmd == "run":
        cfg = with_overrides(cfg, args.set)
        if args.dry_run:
            return dry_run(cfg, args.claude_arg)
        prompt = args.prompt_file.read_text() if args.prompt_file else ROUND_PROMPT
        Supervisor(cfg, args.claude_arg, prompt=prompt, trial=bool(args.prompt_file)).run(allow_other=args.allow_other)
        return 0
    if args.cmd == "complete":
        return complete(args.outcome, args.reason, cause=args.cause, until=args.until,
                        queue_empty_reason=args.queue_empty_reason)
    if args.cmd == "status":
        return status()
    STATE.mkdir(parents=True, exist_ok=True)
    if args.cmd == "clear-halt":
        for name in ("HALT", "STOP", "STOP_AFTER_ROUND", "deadline.json"):
            (STATE / name).unlink(missing_ok=True)
        return 0
    (STATE / {"stop": "STOP", "stop-after-round": "STOP_AFTER_ROUND"}[args.cmd]).touch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
