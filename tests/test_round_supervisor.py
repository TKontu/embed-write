"""The optional round supervisor: completion, carry-safe recycling and the no-endless-wait bound."""

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "round_supervisor", ROOT / "scripts" / "round_supervisor.py"
)
rs = importlib.util.module_from_spec(_spec)
sys.modules["round_supervisor"] = rs  # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(rs)

CFG = rs.Config()
STRONG = rs.Config(default_model="claude-opus-5-5", strong_model="claude-fable-5-2")
T0 = 1_000_000.0


def limit_on_screen(text, now):
    """Use the same selection and reset parsing as Supervisor.observe."""
    notice = rs.limit_notice(text)
    return rs._parse_limit_reset(notice, now) if notice else (False, None)


def tracker(**kw):
    return rs.Tracker(**{"round": 4, "started": T0, "last_progress": T0, **kw})


def obs(after, **kw):
    base = {"now": T0 + after, "status": "idle", "sentinel": None, "activity": T0 + after}
    return rs.Observation(**{**base, **kw})


class FakeHerdr(rs.Herdr):
    """Records which tab is closed; the agent list is scripted."""

    def __init__(self, agents):
        super().__init__(lambda _cmd, _t: (0, "{}"))
        self.listed = agents
        self.closed = []

    def agents(self):
        return self.listed

    def close_tab(self, tab):
        self.closed.append(tab)


class PolicyTests(unittest.TestCase):
    def test_idle_without_sentinel_is_not_completion(self):
        self.assertEqual(rs.decide(CFG, tracker(), obs(60, status="idle")).kind, "wait")

    def test_sentinel_completes_the_round_once_settled(self):
        done = {"outcome": "continue"}
        self.assertEqual(rs.decide(CFG, tracker(), obs(60, sentinel=done)).kind, "next")
        t = tracker()
        self.assertEqual(
            rs.decide(CFG, t, obs(60, sentinel=done, status="working")).kind, "wait"
        )
        late = obs(60 + CFG.settle_s, sentinel=done, status="working")
        self.assertEqual(rs.decide(CFG, t, late).kind, "next")

    def test_a_planner_halt_asks_for_diagnosis_but_operator_stops_still_halt(self):
        asked = rs.decide(CFG, tracker(), obs(1, sentinel={"outcome": "halt", "reason": "r"}))
        self.assertEqual(asked.kind, "halt_requested")
        after = obs(1, sentinel={"outcome": "continue"}, stop_after_round=True)
        self.assertEqual(rs.decide(CFG, tracker(), after).kind, "halt")
        self.assertEqual(rs.decide(CFG, tracker(), obs(1, stop_now=True)).kind, "halt")
        self.assertEqual(rs.decide(CFG, tracker(), obs(1, stop_after_round=True)).kind, "wait")

    def test_a_wait_outcome_carries_its_cause_and_time(self):
        s = {"outcome": "wait", "cause": "executor-limit", "until": T0 + 600, "reason": "codex"}
        action = rs.decide(CFG, tracker(), obs(1, sentinel=s))
        self.assertEqual((action.kind, action.cause, action.until), ("wait_requested", "executor-limit", T0 + 600))

    def test_silence_nudges_after_the_threshold_only(self):
        quiet = obs(CFG.silence_s - 1, activity=T0)
        self.assertEqual(rs.decide(CFG, tracker(), quiet).kind, "wait")
        silent = obs(CFG.silence_s, activity=T0)
        self.assertEqual(rs.decide(CFG, tracker(), silent).kind, "nudge_silent")

    def test_a_heartbeating_session_with_no_outward_progress_still_terminates(self):
        """Transcript writes alone must not extend the round forever."""
        t, kinds, elapsed = tracker(), [], 0
        while elapsed < CFG.round_cap_s and "recycle" not in kinds:
            elapsed += CFG.poll_s
            action = rs.decide(CFG, t, obs(elapsed))  # activity is always "just now"
            kinds.append(action.kind)
            if action.kind.startswith("nudge"):
                t.nudges += 1
                t.last_nudge = T0 + elapsed
        self.assertEqual(kinds.count("nudge_progress"), CFG.max_nudges)
        self.assertEqual(kinds[-1], "recycle")

    def test_round_cap_recycles_a_busy_round(self):
        t = tracker(last_progress=T0 + CFG.round_cap_s)
        self.assertEqual(rs.decide(CFG, t, obs(CFG.round_cap_s)).kind, "recycle")

    def test_vanished_agent_recycles(self):
        self.assertEqual(rs.decide(CFG, tracker(), obs(5, status=None)).kind, "recycle")

    def test_an_unanswered_dialog_is_refused_never_approved(self):
        t = tracker()
        self.assertEqual(rs.decide(CFG, t, obs(10, status="blocked")).kind, "wait")
        late = obs(10 + CFG.blocked_s, status="blocked")
        self.assertEqual(rs.decide(CFG, t, late).kind, "deny")

    def test_usage_limit_waits_without_nudging_but_only_for_a_bounded_time(self):
        t = tracker()
        limited = obs(CFG.silence_s, activity=T0, limited=True)
        self.assertEqual(rs.decide(CFG, t, limited).reason, "usage limit")
        self.assertEqual(t.nudges, 0)
        late = obs(CFG.silence_s + CFG.limit_max_s, activity=T0, limited=True)
        self.assertNotEqual(rs.decide(CFG, t, late).reason, "usage limit")

    def test_breaker_asks_for_a_diagnosing_round_not_a_halt(self):
        t = tracker(main_at_start="a")
        self.assertIsNone(rs.after_round(CFG, t, recycled=True, main_sha="b"))
        self.assertEqual(rs.after_round(CFG, t, recycled=True, main_sha="c").kind, "diagnose")
        t = tracker(main_at_start="a")
        self.assertIsNone(rs.after_round(CFG, t, recycled=False, main_sha="a"))
        self.assertIsNone(rs.after_round(CFG, t, recycled=False, main_sha="a"))
        self.assertIn("main unchanged", rs.after_round(CFG, t, recycled=False, main_sha="a").reason)
        t = tracker(main_at_start="a", recycles=1, no_advance=2, last_cause="x", repeats=1)
        self.assertIsNone(rs.after_round(CFG, t, recycled=False, main_sha="b"))
        self.assertEqual((t.recycles, t.no_advance, t.last_cause, t.repeats), (0, 0, "", 0))

    def test_between_rounds_routes_to_diagnosis_wait_or_a_real_halt(self):
        nxt = rs.Action("next")
        breaker = rs.Action("diagnose", "main unchanged across 3 rounds")
        # an ordinary round: the breaker or a halt request starts a diagnosing round
        t = tracker()
        self.assertEqual(rs.between_rounds(CFG, t, nxt, None).kind, "next")
        self.assertEqual(rs.between_rounds(CFG, t, nxt, breaker).kind, "diagnose")
        self.assertTrue(t.diagnosing)
        t = tracker()
        self.assertEqual(rs.between_rounds(CFG, t, rs.Action("halt_requested", "x"), None).kind, "diagnose")
        # a diagnosing round that acted resumes normal rounds
        t = tracker(diagnosing=True)
        self.assertEqual(rs.between_rounds(CFG, t, nxt, None).kind, "next")
        self.assertFalse(t.diagnosing)
        # it may wait for a named external cause, then diagnose again
        t = tracker(diagnosing=True)
        w = rs.Action("wait_requested", "codex", cause="executor-limit", until=T0 + 600)
        out = rs.between_rounds(CFG, t, w, breaker, now=T0)
        self.assertEqual((out.kind, out.until), ("wait", T0 + 600))
        # once its time has passed, the same unresolved cause twice in a row is a real halt
        late = rs.Action("wait_requested", "codex", cause="executor-limit", until=T0 - 1)
        self.assertEqual(rs.between_rounds(CFG, t, late, breaker, now=T0).until, T0)  # no past waits
        out = rs.between_rounds(CFG, t, late, breaker, now=T0)
        self.assertEqual(out.kind, "halt")
        self.assertIn("executor-limit", out.reason)

    def test_a_frozen_main_escalates_even_when_diagnosing_rounds_claim_they_acted(self):
        # review of #359: breaker-triggered diagnosis must count as a cause and escalate
        t = tracker(main_at_start="a")
        cont = rs.Action("next")
        routes = []
        for _ in range(6):
            breaker = rs.after_round(CFG, t, recycled=False, main_sha="a")
            routes.append(rs.between_rounds(CFG, t, cont, breaker).kind)
            if routes[-1] == "halt":
                break
        self.assertEqual(routes, ["next", "next", "diagnose", "diagnose", "halt"])

    def test_continue_without_progress_keeps_the_count_and_progress_resets_it(self):
        t = tracker(main_at_start="a", diagnosing=True, last_cause="no-advance", repeats=1)
        breaker = rs.after_round(CFG, t, recycled=False, main_sha="b")  # main advanced
        self.assertIsNone(breaker)
        self.assertEqual(rs.between_rounds(CFG, t, rs.Action("next"), breaker).kind, "next")
        self.assertEqual((t.repeats, t.last_cause, t.diagnosing), (0, "", False))

    def test_a_pending_external_wait_does_not_escalate_until_its_time_has_passed(self):
        t = tracker(diagnosing=True)
        w = rs.Action("wait_requested", "codex", cause="executor-limit", until=T0 + 5 * CFG.wait_max_s)
        for _ in range(4):  # a multi-day limit: wait, re-diagnose, wait again
            self.assertEqual(rs.between_rounds(CFG, t, w, None, now=T0).kind, "wait")
        past = rs.Action("wait_requested", "codex", cause="executor-limit", until=T0 - 1)
        self.assertEqual(rs.between_rounds(CFG, t, past, None, now=T0).kind, "wait")
        self.assertEqual(rs.between_rounds(CFG, t, past, None, now=T0).kind, "halt")

    def test_a_halt_without_a_cause_code_uses_one_stable_cause(self):
        a = rs.decide(CFG, tracker(), obs(1, sentinel={"outcome": "halt", "reason": "first words"}))
        b = rs.decide(CFG, tracker(), obs(1, sentinel={"outcome": "halt", "reason": "other words"}))
        self.assertEqual(a.cause, b.cause)

    def test_a_wait_on_running_lanes_is_capped_at_the_lane_cap(self):
        # a wait "for lanes" was 12 h; a 2 h lane then idled the loop ~10 h
        t = tracker(diagnosing=True)
        for cause in ("lane-running", "lanes-running"):
            w = rs.Action("wait_requested", "r", cause=cause, until=T0 + CFG.wait_max_s)
            self.assertEqual(rs.between_rounds(CFG, t, w, None, now=T0).until, T0 + CFG.lane_wait_max_s)
            t = tracker(diagnosing=True)

    def test_waiting_on_running_lanes_never_escalates_to_a_halt(self):
        # review of #623: a lane wait without --until counted as unresolved and halted after ~1 h
        t = tracker(diagnosing=True)
        for until in (None, None, None, T0 - 1, T0 - 1):
            w = rs.Action("wait_requested", "lane still running", cause="lane-running", until=until)
            self.assertEqual(rs.between_rounds(CFG, t, w, None, now=T0).kind, "wait")

    def test_a_lane_wait_with_a_past_or_missing_until_still_waits_the_lane_cap(self):
        # review 2 of #623: a past --until gave a 0 s wait, so diagnosing rounds spun every gap_s
        for until in (None, T0 - 1, T0):
            t = tracker(diagnosing=True)
            w = rs.Action("wait_requested", "r", cause="lane-running", until=until)
            self.assertEqual(rs.between_rounds(CFG, t, w, None, now=T0).until, T0 + CFG.lane_wait_max_s)

    def test_a_wait_on_running_lanes_is_followed_by_a_normal_round(self):
        # 66 of the 68 diagnosing rounds of the agy era followed an ordinary lane wait (D-017).
        w = rs.Action("wait_requested", "A550 still running", cause="lane-running")
        for t in (tracker(), tracker(diagnosing=True, diagnose_reason="earlier")):
            out = rs.between_rounds(CFG, t, w, None, now=T0)
            self.assertEqual((out.kind, out.until), ("wait", T0 + CFG.lane_wait_max_s))
            self.assertFalse(t.diagnosing)
            kind = rs.round_kind(t)
            self.assertEqual((kind, rs.model_args(kind, CFG)), ("normal", []))
        # every other wait, and a halt request, still lead to a diagnosing round
        for ended in (rs.Action("wait_requested", "codex", cause="executor-limit", until=T0 + 600),
                      rs.Action("wait_requested", "codex", cause="executor-limit"),
                      rs.Action("halt_requested", "done", cause="goal")):
            t = tracker()
            rs.between_rounds(CFG, t, ended, None, now=T0)
            self.assertEqual((t.diagnosing, t.diagnose_reason), (True, ended.reason))

    def test_a_frozen_main_still_reaches_a_diagnosing_round_through_lane_waits(self):
        # The breaker is not escaped: main unchanged across max_no_advance rounds is diagnosed.
        t = tracker(main_at_start="a")
        w = rs.Action("wait_requested", "lane still running", cause="lane-running")
        kinds = []
        for _ in range(CFG.max_no_advance + 2):
            breaker = rs.after_round(CFG, t, recycled=False, main_sha="a")
            self.assertEqual(rs.between_rounds(CFG, t, w, breaker, now=T0).kind, "wait")  # never a halt
            kinds.append(rs.round_kind(t))
        self.assertEqual(kinds, ["normal", "normal", "diagnose", "diagnose", "diagnose"])
        self.assertEqual(t.diagnose_reason, "main unchanged across 5 rounds")
        # diagnosing rounds that then end without moving main still halt on the repeated cause
        routes = []
        for _ in range(2):
            breaker = rs.after_round(CFG, t, recycled=False, main_sha="a")
            routes.append(rs.between_rounds(CFG, t, rs.Action("next"), breaker, now=T0).kind)
        self.assertEqual(routes, ["diagnose", "halt"])
        # lane waits and plain rounds mixed: the third round without an advance is diagnosed
        t = tracker(main_at_start="a")
        for ended in (rs.Action("next"), w, rs.Action("next")):
            route = rs.between_rounds(
                CFG, t, ended, rs.after_round(CFG, t, recycled=False, main_sha="a"), now=T0)
        self.assertEqual((route.kind, t.diagnosing), ("diagnose", True))
        # an advance of main returns the loop to normal rounds
        t = tracker(main_at_start="a", diagnosing=True, no_advance=5)
        rs.between_rounds(CFG, t, w, rs.after_round(CFG, t, recycled=False, main_sha="b"), now=T0)
        self.assertFalse(t.diagnosing)

    def test_a_wait_is_capped(self):
        t = tracker(diagnosing=True)
        w = rs.Action("wait_requested", "r", cause="c", until=T0 + 10 * CFG.wait_max_s)
        out = rs.between_rounds(CFG, t, w, None, now=T0)
        self.assertEqual(out.until, T0 + CFG.wait_max_s)

    def test_only_a_badly_stuck_loop_uses_the_strong_model(self):
        # D-128: no scheduled strong rounds; a first diagnosis runs on the default model
        cfg = STRONG
        self.assertEqual(rs.round_kind(tracker()), "normal")
        t = tracker(main_at_start="a")
        kinds = []
        for _ in range(CFG.max_no_advance + 1):
            rs.between_rounds(CFG, t, rs.Action("next"),
                              rs.after_round(CFG, t, recycled=False, main_sha="a"), now=T0)
            kinds.append(rs.round_kind(t))
        self.assertEqual(kinds, ["normal", "normal", "diagnose", "stuck"])
        self.assertEqual([rs.model_args(k, cfg)[1] for k in ("normal", "diagnose", "stuck")],
                         ["claude-opus-5-5", "claude-opus-5-5", "claude-fable-5-2"])
        # main moved: the next diagnosis starts on the default model again
        rs.between_rounds(CFG, t, rs.Action("next"),
                          rs.after_round(CFG, t, recycled=False, main_sha="b"), now=T0)
        self.assertEqual((rs.round_kind(t), t.stuck), ("normal", False))

    def test_a_planner_that_gives_up_is_stuck_but_one_that_waits_is_not(self):
        halt = rs.Action("halt_requested", "no way on", cause="other")
        t, seen = tracker(), []
        for _ in range(3):
            route = rs.between_rounds(CFG, t, halt, None, now=T0).kind
            seen.append((route, rs.round_kind(t)))
        # the default model diagnoses first, then one strong round, then the operator
        self.assertEqual(seen, [("diagnose", "diagnose"), ("diagnose", "stuck"), ("halt", "normal")])
        # another cause from the strong round does not buy a second one
        t = tracker(diagnosing=True, stuck=True, strong_used=True, last_cause="other", repeats=1)
        out = rs.between_rounds(CFG, t, rs.Action("halt_requested", "x", cause="new"), None, now=T0)
        self.assertEqual(out.kind, "halt")
        # a reached goal or an owed operator decision is no reason for the strong model
        for cause in ("goal", "goal-reached", "Blocked-on-Operator", "owed-decision"):
            t = tracker()
            owed = rs.Action("halt_requested", "x", cause=cause)
            self.assertEqual(rs.between_rounds(CFG, t, owed, None, now=T0).kind, "diagnose")
            self.assertEqual(rs.round_kind(t), "diagnose")
            self.assertEqual(rs.between_rounds(CFG, t, owed, None, now=T0).kind, "halt")
        # LP-22 (6): "owed" is a word of the cause, not a part of "allowed"
        for cause, second in (("tool-not-allowed", "stuck"), ("allowed-paths", "stuck"),
                              ("owed", "normal"), ("decision_owed", "normal")):
            with self.subTest(cause=cause):
                t = tracker()
                for _ in range(2):
                    rs.between_rounds(CFG, t, rs.Action("halt_requested", "x", cause=cause), None, now=T0)
                self.assertEqual(rs.round_kind(t), second)
        t = tracker()
        rs.between_rounds(CFG, t, rs.Action("wait_requested", "codex", cause="executor-limit"), None, now=T0)
        self.assertEqual(rs.round_kind(t), "diagnose")

    def test_a_strong_round_that_waits_does_not_buy_a_second_one(self):
        # review of #1660: the wait cleared `stuck`, so strong rounds repeated and the halt was lost
        give_up = rs.Action("halt_requested", "no way on", cause="tool-broken")
        go_on = rs.Action("next")
        for failed in (give_up, go_on):
            for cause, until in (("tool-broken", T0 - 1), ("lane-running", None), ("ci", T0 + 600)):
                with self.subTest(failed=failed.kind, wait=cause):
                    t, kinds, route = tracker(main_at_start="a", no_advance=2), [], None
                    ended = failed
                    for _ in range(12):
                        breaker = rs.after_round(CFG, t, recycled=False, main_sha="a")
                        route = rs.between_rounds(CFG, t, ended, breaker, now=T0)
                        if route.kind == "halt":
                            break
                        kinds.append(rs.round_kind(t))
                        ended = (rs.Action("wait_requested", "w", cause=cause, until=until)
                                 if kinds[-1] == "stuck" else failed)
                    self.assertEqual((route.kind, kinds.count("stuck")), ("halt", 1), kinds)
        # only an advance of main makes a later problem a new one, after a usage limit too
        for limited in (False, True):
            t = tracker(main_at_start="a", strong_used=True, had_limit=limited, limit_stated=limited)
            rs.after_round(CFG, t, recycled=False, main_sha="a")
            self.assertTrue(t.strong_used)
            rs.after_round(CFG, t, recycled=False, main_sha="b")
            self.assertFalse(t.strong_used)

    def test_repeated_lane_waits_with_a_frozen_main_are_not_stuck(self):
        t = tracker(main_at_start="a")
        w = rs.Action("wait_requested", "lane still running", cause="lane-running")
        for _ in range(CFG.max_no_advance + 2):
            rs.between_rounds(CFG, t, w, rs.after_round(CFG, t, recycled=False, main_sha="a"), now=T0)
        self.assertEqual(rs.round_kind(t), "diagnose")

    def test_overrides_shorten_timers_and_reject_unknown_keys(self):
        self.assertEqual(rs.with_overrides(CFG, ["silence_s=60"]).silence_s, 60)
        with self.assertRaises(TypeError):
            rs.with_overrides(CFG, ["nope=1"])

    def test_phase_shows_a_dead_supervisor_and_a_halt(self):
        self.assertEqual(
            rs.phase_of(halt=None, alive=False, stopping=False)[0], "SUPERVISOR DOWN"
        )
        self.assertEqual(
            rs.phase_of(halt={"reason": "r"}, alive=False, stopping=False), ("HALTED", "r")
        )
        self.assertEqual(rs.phase_of(halt=None, alive=True, stopping=True)[0], "STOPPING")


class StateTests(unittest.TestCase):
    """Tests that touch the supervisor's state directory, redirected to a temp dir."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        rs._WARNED.clear()  # warn_once state must not leak between tests
        for name in ("STATE", "ROOT"):
            patcher = mock.patch.object(rs, name, self.tmp)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_diagnosing_round_gets_the_diagnose_prompt(self):
        sent = []

        class Recording(FakeHerdr):
            def new_tab(self):
                return "t", "p"

            def start(self, *_a):
                return None

            def prompt(self, text):
                sent.append(text)
                return 0, ""

        sup = rs.Supervisor(CFG, (), Recording([]))
        sup.t = rs.Tracker(diagnosing=True, diagnose_reason="main unchanged across 3 rounds")
        with mock.patch.object(rs.time, "sleep"), mock.patch.object(rs, "main_sha", lambda _r: "a"):
            sup.begin_round(5)
        self.assertIn("DIAGNOSING ROUND", sent[0])
        self.assertIn("main unchanged across 3 rounds", sent[0])
        sup.t = rs.Tracker()
        with mock.patch.object(rs.time, "sleep"), mock.patch.object(rs, "main_sha", lambda _r: "a"):
            sup.begin_round(6)
        self.assertNotIn("DIAGNOSING ROUND", sent[1])

    def test_lane_waits_start_normal_rounds_until_the_breaker_trips(self):
        sent, started, waits = [], [], []

        class Recording(FakeHerdr):
            def new_tab(self):
                return "t", "p"

            def start(self, _pane, _session, _round, extra):
                started.append(list(extra))

            def prompt(self, text):
                sent.append(text)
                return 0, ""

        sup = rs.Supervisor(rs.with_overrides(CFG, ["gap_s=0"]), (), Recording([]))
        sup.t = rs.Tracker(round=4, started=T0, last_progress=T0, main_at_start="{}")
        sup.wait_until = lambda route: waits.append(route.until - rs.time.time()) or True
        with mock.patch.object(rs.time, "sleep"):
            for round_no in range(4, 4 + CFG.max_no_advance):  # main never moves
                rs._dump(self.tmp / "complete.json", {
                    "round": round_no, "outcome": "wait", "cause": "lane-running", "reason": "A550"})
                self.assertTrue(sup.step())
        for prompt in sent[:2]:
            self.assertFalse(prompt.startswith("DIAGNOSING ROUND"))
        self.assertIn("because: main unchanged across 3 rounds", sent[2])
        for args in started:  # D-128: a first diagnosis stays on the default model
            self.assertNotIn("--model", args)
        for waited in waits:
            self.assertAlmostEqual(waited, CFG.lane_wait_max_s, delta=5)

    def test_wait_news_names_the_round_that_follows(self):
        sup = rs.Supervisor(CFG, (), FakeHerdr([]))
        for diagnosing, expected in ((False, "then the next round"), (True, "then diagnosing again")):
            sup.t = rs.Tracker(diagnosing=diagnosing)
            self.assertTrue(sup.wait_until(rs.Action("wait", "r", cause="lane-running", until=0)))
            self.assertTrue(rs.read_news()[-1]["text"].endswith(expected))

    def test_a_wait_ends_early_when_a_lane_reports(self):
        sup = rs.Supervisor(rs.with_overrides(CFG, ["poll_s=0", "fingerprint_s=0"]), (), FakeHerdr([]))
        signals = iter(["a", "a", None, "b"])  # None (probe failure) never counts as a change
        sup.wake_signal = lambda: next(signals)
        clock = iter(range(0, 10_000, 100))
        route = rs.Action("wait", "r", cause="lane-running", until=5_000)
        with mock.patch.object(rs.time, "sleep"), mock.patch.object(rs.time, "time", lambda: next(clock)):
            self.assertTrue(sup.wait_until(route))
        self.assertIn("ended early", (self.tmp / "supervisor.log").read_text())

    def test_an_unchanged_signal_waits_out_the_time(self):
        sup = rs.Supervisor(rs.with_overrides(CFG, ["poll_s=0", "fingerprint_s=0"]), (), FakeHerdr([]))
        sup.wake_signal = lambda: "same"
        clock = iter(range(0, 10_000, 100))
        route = rs.Action("wait", "r", cause="executor-limit", until=5_000)
        with mock.patch.object(rs.time, "sleep"), mock.patch.object(rs.time, "time", lambda: next(clock)):
            self.assertTrue(sup.wait_until(route))
        self.assertNotIn("ended early", (self.tmp / "supervisor.log").read_text() if (self.tmp / "supervisor.log").exists() else "")

    def test_wake_signal_sees_a_new_lane_result_and_survives_probe_errors(self):
        class Lanes(FakeHerdr):
            def agents(self):
                return [{"name": rs.LANE_PREFIX + "r1-a1", "agent_status": "working"}]

        sup = rs.Supervisor(CFG, (), Lanes([]))
        with mock.patch.object(rs, "fingerprint", lambda _r: "main+prs"):
            before = sup.wake_signal()
            (self.tmp / ".agent-runs" / "R1" / "results").mkdir(parents=True)
            (self.tmp / ".agent-runs" / "R1" / "results" / "A1.json").write_text("{}")
            self.assertNotEqual(sup.wake_signal(), before)
            with mock.patch.object(Lanes, "agents", side_effect=OSError("herdr gone")):
                self.assertIsNone(sup.wake_signal())

    def test_wake_signal_sees_a_lane_result_file_under_incoming_but_not_its_logs(self):
        sup = rs.Supervisor(CFG, (), FakeHerdr([]))
        incoming = self.tmp / ".agent-runs" / "R1" / "incoming"
        incoming.mkdir(parents=True)
        with mock.patch.object(rs, "fingerprint", lambda _r: "main+prs"), \
                mock.patch.object(FakeHerdr, "agents", lambda _self: [], create=True):
            before = sup.wake_signal()
            result = incoming / "A1-1.json"
            result.write_text("{}")
            os.utime(result, ns=(1_000_000_000, 1_000_000_000))
            first = sup.wake_signal()
            self.assertNotEqual(first, before)
            os.utime(result, ns=(2_000_000_000, 2_000_000_000))  # rewritten later
            second = sup.wake_signal()
            self.assertNotEqual(second, first)
            for name in ("A1.log", "A1.sh", "A1.md", "A1-2.json.tmp"):
                (incoming / name).write_text("x")
            self.assertEqual(sup.wake_signal(), second)
            for name in ("A1.log", "A1.sh", "A1.md", "A1-2.json.tmp"):
                (incoming / name).write_text("grown")
                os.utime(incoming / name, ns=(3_000_000_000, 3_000_000_000))
            self.assertEqual(sup.wake_signal(), second)
            with mock.patch.object(rs, "fingerprint", lambda _r: None):
                self.assertIsNone(sup.wake_signal())

    def test_a_wait_on_lanes_ends_early_when_a_result_file_appears_under_incoming(self):
        sup = rs.Supervisor(rs.with_overrides(CFG, ["poll_s=0", "fingerprint_s=0"]), (), FakeHerdr([]))
        incoming = self.tmp / ".agent-runs" / "R1" / "incoming"
        incoming.mkdir(parents=True)
        (incoming / "A1.log").write_text("running")
        ticks = iter(range(0, 10_000, 100))

        def clock():
            t = next(ticks)
            (incoming / "A1.log").write_text(f"running {t}")  # the lane log grows throughout
            if t == 1_000:
                (incoming / "A1-1.json").write_text("{}")
            return t

        route = rs.Action("wait", "r", cause="lane-running", until=5_000)
        with mock.patch.object(rs, "fingerprint", lambda _r: "main+prs"), \
                mock.patch.object(FakeHerdr, "agents", lambda _self: [], create=True), \
                mock.patch.object(rs.time, "sleep"), mock.patch.object(rs.time, "time", clock):
            self.assertTrue(sup.wait_until(route))
            self.assertLess(rs.time.time(), 2_000)
        self.assertIn("ended early", (self.tmp / "supervisor.log").read_text())

    def test_a_wait_obeys_the_operator_stop(self):
        sup = rs.Supervisor(rs.with_overrides(CFG, ["poll_s=0"]), (), FakeHerdr([]))
        (self.tmp / "STOP").touch()
        route = rs.Action("wait", "r", cause="executor-limit", until=rs.time.time() + 3600)
        with mock.patch.object(rs.time, "sleep"):
            self.assertFalse(sup.wait_until(route))
        self.assertIn("operator stop", (self.tmp / "HALT").read_text())

    def launcher(self, sent, started, fail_model=False, refuse_prompt=False):
        class Recording(FakeHerdr):
            def new_tab(self):
                return "t", "p"

            def start(self, pane, session, round_no, extra):
                started.append(list(extra))
                if fail_model and "--model" in extra:
                    raise RuntimeError("herdr agent start: model unavailable")

            def prompt(self, text):
                sent.append(text)
                return (1, "refused") if refuse_prompt else (0, "")

        return Recording([])

    def begin(self, sup, round_no, sha="a"):
        with mock.patch.object(rs.time, "sleep"), mock.patch.object(rs, "main_sha", lambda _r: sha):
            sup.begin_round(round_no)

    def test_main_moving_between_rounds_gives_a_later_problem_its_strong_round(self):
        # LP-22 (5): the new round's baseline hid an advance made during a wait between rounds
        for before, sha, stuck, used in (
            ("a", "b", False, False),
            ("a", "a", False, True),
            ("a", "", False, True),  # a failed probe is no advance
            ("", "b", False, True),  # nothing to compare with
            ("a", "b", True, True),  # this round is the strong one: it is being spent now
        ):
            with self.subTest(before=before, sha=sha, stuck=stuck):
                sup = rs.Supervisor(STRONG, (), self.launcher([], []))
                sup.t = rs.Tracker(main_at_start=before, strong_used=True, stuck=stuck, diagnosing=stuck)
                self.begin(sup, 2, sha)
                # LP-24 (1): a failed probe keeps the last known main, else the next one looks like an advance
                self.assertEqual((sup.t.strong_used, sup.t.main_at_start), (used, sha or before))

    def test_the_kind_of_a_round_survives_a_supervisor_restart(self):
        # LP-23 (5): an adopted stuck round was taken for a normal one, and its model reported
        for flags, kind in (
            ({"diagnosing": True, "stuck": True, "strong_used": True}, "stuck"),
            ({"diagnosing": True}, "diagnose"),
            ({"strong_used": True}, "normal"),
        ):
            with self.subTest(kind=kind):
                herdr = self.launcher([], [])
                sup = rs.Supervisor(STRONG, (), herdr)
                sup.t = rs.Tracker(main_at_start="a", **flags)
                self.begin(sup, 3)
                herdr.listed = [{"name": rs.AGENT}]
                again = rs.Supervisor(STRONG, (), herdr)
                self.assertTrue(again.adopt())
                self.assertEqual(rs.round_kind(again.t), kind)
                self.assertEqual(again.t.strong_used, flags.get("strong_used", False))
                if kind == "stuck":  # and it does not buy a second strong round
                    asked = rs.Action("halt_requested", "x", cause="other")
                    self.assertEqual(rs.between_rounds(CFG, again.t, asked, None, now=T0).kind, "halt")

    def restart(self, sha, cfg=STRONG):
        """`run` after a restart between rounds (no planner agent), up to the start of its first round."""
        sup = rs.Supervisor(cfg, (), self.launcher([], []))
        with (
            mock.patch.object(rs.Supervisor, "preflight"),
            mock.patch.object(rs.Supervisor, "pin_model"),
            mock.patch.object(rs.Supervisor, "step", return_value=False),
            mock.patch.object(rs.time, "sleep"),
            mock.patch.object(rs, "main_sha", lambda _r: sha),
        ):
            sup.run(allow_other=False)
        return sup

    def after_a_failed_diagnosis(self, sup):
        """What follows when a diagnosing round on the default model asks to halt."""
        t = rs.dataclasses.replace(sup.t, diagnosing=True, stuck=False)
        route = rs.between_rounds(CFG, t, rs.Action("halt_requested", "x", cause="other"), None, now=T0)
        return "halt" if route.kind == "halt" else rs.round_kind(t)

    def test_a_restart_between_rounds_neither_buys_nor_loses_a_strong_round(self):
        # LP-24 (1): adopt() returned before it read the flag, so every restart freed the round
        for shas, used in (
            (["a"], True),
            (["a", "a"], True),
            (["b"], False),  # main moved while the supervisor was down
            ([""], True),
            (["", "a"], True),  # a failed look-up hides neither a standstill
            (["", "b"], False),  # nor an advance
        ):
            for cfg in (STRONG, rs.dataclasses.replace(STRONG, runner="agy")):
                with self.subTest(shas=shas, runner=cfg.runner):
                    spent = rs.Supervisor(STRONG, (), self.launcher([], []))
                    spent.t = rs.Tracker(main_at_start="a", diagnosing=True, stuck=True, strong_used=True)
                    self.begin(spent, 3)
                    for sha in shas:
                        sup = self.restart(sha, cfg)
                    self.assertEqual(sup.t.strong_used, used)
                    self.assertEqual(self.after_a_failed_diagnosis(sup), "halt" if used else "stuck")
                    self.assertEqual(rs._load(self.tmp / "current.json")["strong_used"], used)

    def test_a_restart_that_cannot_read_the_flag_takes_the_round_as_spent_until_main_moves(self):
        old = {"round": 3, "session": "s", "tab": "t", "started": T0}
        for content, sha, used in (
            (None, "a", False),  # no file: no round was ever started here
            (json.dumps({**old, "main_at_start": "a"}).encode(), "a", True),
            (json.dumps({**old, "main_at_start": "a"}).encode(), "b", False),
            (json.dumps(old).encode(), "a", True),
            (b"{", "a", True),
            (b"", "a", True),
            (b"[]", "a", True),
            (b"\xff", "a", True),
            (b"{", "", True),
        ):
            with self.subTest(content=content, sha=sha):
                path = self.tmp / "current.json"
                path.unlink(missing_ok=True)
                if content is not None:
                    path.write_bytes(content)
                sup = self.restart(sha)
                self.assertEqual(sup.t.strong_used, used)
                rs.after_round(CFG, sup.t, recycled=False, main_sha=sha or "a")
                self.assertEqual(sup.t.strong_used, used)  # main has not moved
                self.begin(sup, 2, sha or "a")
                rs.after_round(CFG, sup.t, recycled=False, main_sha="c")
                self.assertFalse(sup.t.strong_used)  # never lost for good

    def test_a_failed_look_up_at_the_strong_rounds_start_does_not_free_it_at_a_restart(self):
        # main moved in the diagnosing round, so the strong round's baseline is the moved main
        sup = self.supervising([])
        sup.t.diagnosing, sup.t.main_at_start, sup.fp_at = True, "a", rs.time.time()
        rs._dump(self.tmp / "complete.json",
                 {"round": 4, "outcome": "halt", "cause": "other", "reason": "x"})
        sup.herdr.listed = []
        with (
            mock.patch.object(rs.time, "sleep"),
            mock.patch.object(rs, "main_sha", side_effect=["b", ""]),
            mock.patch.object(rs.loop_models, "audit", lambda *_a, **_k: []),
        ):
            self.assertTrue(sup.step())
        self.assertEqual(rs.round_kind(sup.t), "stuck")
        self.assertTrue(self.restart("b").t.strong_used)
        self.assertFalse(self.restart("c").t.strong_used)

    def test_a_restart_between_rounds_goes_on_from_the_stored_number(self):
        # LP-25: adopt() returned before it took the number, so every restart began round 1 again
        for cfg in (STRONG, rs.dataclasses.replace(STRONG, runner="agy")):
            with self.subTest(runner=cfg.runner):
                self.begin(rs.Supervisor(STRONG, (), self.launcher([], [])), 7)
                rs._dump(self.tmp / "complete.json", {"round": 7, "outcome": "continue"})
                for expected in (8, 9):  # each restart begins one round
                    sup = self.restart("a", cfg)
                    self.assertEqual(sup.t.round, expected)
                    self.assertEqual(rs._load(self.tmp / "current.json")["round"], expected)
                    self.assertEqual(rs.read_news()[-1]["text"], f"Round {expected} started")

    def test_a_restart_without_a_stored_number_begins_round_1(self):
        old = {"session": "s", "tab": "t", "started": T0}
        contents = [None, b"", b"{", b"[]", b"\xff", json.dumps(old).encode()]
        contents += [json.dumps({**old, "round": bad}).encode() for bad in ("x", None, [7], True)]
        for content in contents:
            for cfg in (STRONG, rs.dataclasses.replace(STRONG, runner="agy")):
                with self.subTest(content=content, runner=cfg.runner):
                    path = self.tmp / "current.json"
                    path.unlink(missing_ok=True)
                    if content is not None:
                        path.write_bytes(content)
                    self.assertEqual(self.restart("a", cfg).t.round, 1)
                    self.assertEqual(rs._load(path)["round"], 1)

    def test_an_adopted_round_keeps_its_number(self):
        cur = {"round": 7, "session": "s", "tab": "t", "started": T0}
        for agents, extra in (
            ([{"name": rs.AGENT}], {}),
            ([], {"usage_limit": {"had_limit": True}}),  # a limit wait is adopted without its agent
        ):
            with self.subTest(agents=agents), mock.patch.object(FakeHerdr, "agents", lambda _s: agents):
                rs._dump(self.tmp / "current.json", {**cur, **extra})
                sup = self.restart("a")
                self.assertEqual((sup.t.round, sup.session), (7, "s"))
                self.assertEqual(rs._load(self.tmp / "current.json"), {**cur, **extra})  # none begun

    def step_to_the_next_round(self, sup):
        rs._dump(self.tmp / "complete.json", {"round": sup.t.round, "outcome": "continue"})
        sup.herdr.listed = []
        with mock.patch.object(rs.time, "sleep"):
            self.assertTrue(sup.step())

    def supervising(self, started, **cfg):
        """A supervisor in round 4 on the test table, its planner at work."""
        for target, name, value in (
            (rs, "CONFIG", RoleModelTests.CONFIG),
            (rs.loop_models, "lane_paths", lambda _r: []),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        herdr = self.launcher([], started)
        herdr.listed = [{"name": rs.AGENT, "agent_status": "working"}]
        sup = rs.Supervisor(rs.Config(gap_s=0, default_model="claude-opus-5-5", **cfg), (), herdr)
        now = rs.time.time()
        sup.t = rs.Tracker(round=4, started=now, last_progress=now, main_at_start="{}")
        return sup

    def test_run_settles_the_models_before_it_starts_anything(self):
        # LP-23 (3): red when pin_model leaves run()
        started = []
        sup = self.supervising(started)
        sup.herdr.listed = []
        with (
            mock.patch.object(rs.Supervisor, "preflight") as preflight,
            mock.patch.object(rs.Supervisor, "step", return_value=False),
            mock.patch.object(rs.time, "sleep"),
        ):
            sup.run(allow_other=False)
            self.assertIn("Agent(model:fable)", started[0][started[0].index("--settings") + 1])
            self.assertEqual(started[0][-2:], ["--model", "claude-opus-5-5"])
            preflight.reset_mock()
            bad = rs.Supervisor(rs.Config(default_model="claude-fable-5-2"), (), sup.herdr)
            with self.assertRaisesRegex(SystemExit, "refusing: claude-fable-5-2"):
                bad.run(allow_other=False)
            preflight.assert_not_called()
        self.assertEqual(len(started), 1)

    def test_every_finished_round_is_audited(self):
        # LP-23 (3): red when audit_models leaves step()
        sup = self.supervising([])
        found = [("claude-fable-5-2", "lane-a1", 3)]
        with mock.patch.object(rs.loop_models, "audit", lambda *_a, **_k: found):
            self.step_to_the_next_round(sup)
        issues = [e["text"] for e in rs.read_news() if e["kind"] == "issue"]
        self.assertEqual(issues, ["Models outside the table: claude-fable-5-2 x3 in lane-a1"])

    def test_a_lane_removed_during_the_round_is_audited_at_its_end(self):
        # LP-23 (3): red when the polls no longer note the lanes, or the audit no longer reads them
        sup, read = self.supervising([]), []
        with mock.patch.object(rs.loop_models, "lane_paths", lambda _r: [Path("/w/a1")]):
            self.assertTrue(sup.step())
        with mock.patch.object(
            rs.loop_models, "audit", lambda *_a, **kw: read.append(list(kw["lanes"])) or []
        ):
            self.step_to_the_next_round(sup)
        self.assertEqual(read, [[Path("/w/a1")]])

    def test_only_the_main_transcript_of_a_stuck_round_may_run_on_the_strong_model(self):
        # LP-23 (2): a subagent without a named model inherits the strong one
        sup = self.supervising([], strong_model="claude-fable-5-2")
        sup.session = "plan"
        home = self.tmp / "home"
        with mock.patch.object(Path, "home", return_value=home):
            logs = rs.loop_models.claude_logs(self.tmp)
            for name, replies in (("plan", 5), ("plan/subagents/agent-1", 2), ("plan/subagents/agent-2", 1)):
                path = logs / f"{name}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps({
                    "type": "assistant", "timestamp": "2100-01-01T00:00:00Z",
                    "message": {"id": f"{name}{i}", "model": "claude-fable-5-2"}}) + "\n"
                    for i in range(replies)))
            (logs / "plan/subagents/agent-2.meta.json").write_text('{"agentType": "fable-consult"}')
            sup.t.started = 1.0  # both audits read the whole time
            sup.t.diagnosing = sup.t.stuck = True
            sup.audit_models(1.0)
            sup.t.diagnosing = sup.t.stuck = False
            sup.audit_models(1.0)
        stuck, normal = [e["text"] for e in rs.read_news()]
        self.assertEqual(stuck, "Models outside the table: claude-fable-5-2 x2 in planner subagent")
        self.assertIn("claude-fable-5-2 x5 in planner,", normal)

    def test_a_config_that_breaks_during_a_round_does_not_stop_the_loop(self):
        started = []
        sup = self.supervising(started)
        (self.tmp / ".agent").mkdir()
        (self.tmp / ".agent/config.toml").write_text("[supervisor\n")
        self.assertTrue(sup.step())
        self.step_to_the_next_round(sup)
        self.assertEqual((sup.t.round, len(started)), (5, 1))
        self.assertNotIn("tick error", (self.tmp / "supervisor.log").read_text())

    def test_a_stuck_round_says_it_is_the_one_strong_round(self):
        sent, started = [], []
        sup = rs.Supervisor(STRONG, (), self.launcher(sent, started))
        sup.t = rs.Tracker(diagnosing=True, stuck=True, diagnose_reason="main unchanged")
        self.begin(sup, 3)
        self.assertTrue(sent[0].startswith("STRONG-MODEL ROUND (D-128)"))
        self.assertIn("DIAGNOSING ROUND", sent[0])
        self.assertEqual(started[0][-2:], ["--model", STRONG.strong_model])
        self.assertTrue(sup.t.stuck)
        self.assertIn("diagnosis failed: main unchanged", (self.tmp / "supervisor.log").read_text())

    def test_f2_a_stuck_round_falls_back_to_the_default_model(self):
        sent, started = [], []
        cfg = rs.Config(strong_model="claude-fable-5-2")
        sup = rs.Supervisor(cfg, (), self.launcher(sent, started, fail_model=True))
        sup.t = rs.Tracker(diagnosing=True, stuck=True, diagnose_reason="x")
        with mock.patch.object(rs, "log") as logged:
            self.begin(sup, 3)
        self.assertEqual(len(started), 2)
        self.assertNotIn("--model", started[1])
        self.assertIn("DIAGNOSING ROUND", sent[0])
        self.assertTrue(any("fall" in str(c) for c in logged.call_args_list))

    def test_f5_strong_model_comes_from_the_project_config(self):
        for runner in rs.RUNNERS:  # LP-23: unset is settled from the table, never by the code
            cfg = rs.config_from({"supervisor": {"runner": runner}})
            self.assertEqual((cfg.strong_model, rs.Config().strong_model), ("", ""))
        cfg = rs.config_from({"supervisor": {"strong_model": "claude-opus-5-5"}})
        self.assertEqual(cfg.strong_model, "claude-opus-5-5")
        self.assertEqual(rs.model_args("stuck", cfg), ["--model", "claude-opus-5-5"])

    def test_every_round_names_its_model(self):
        # D-127: an unnamed model inherits the user's default, which was Fable on 2026-12-18
        cfg = rs.config_from({})
        self.assertEqual(rs.model_args("normal", cfg), ["--model", "claude-opus-5-5"])
        cfg = rs.config_from({"supervisor": {"default_model": "claude-sonnet-5-5"}})
        self.assertEqual(rs.model_args("normal", cfg), ["--model", "claude-sonnet-5-5"])
        self.assertEqual(rs.model_args("stuck", cfg), ["--model", "claude-sonnet-5-5"])
        self.assertEqual(rs.model_args("normal", rs.config_from({"supervisor": {"runner": "agy"}})), [])
        over = rs.config_from({"supervisor": {"runner": "agy", "default_model": "x"}}, runner_override="claude")
        self.assertEqual(over.default_model, "claude-opus-5-5")

    def test_invalid_default_model_warns_and_uses_the_default(self):
        for bad in (5, ["m"], "", "  "):
            rs._WARNED.clear()
            with self.subTest(value=bad), mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
                cfg = rs.config_from({"supervisor": {"default_model": bad}})
                self.assertEqual(cfg.default_model, "claude-opus-5-5")
                self.assertIn("default_model", err.getvalue())

    def test_a_failed_strong_start_falls_back_to_the_named_default_model(self):
        sent, started, calls = [], [], []
        herdr = self.launcher(sent, started)
        real = herdr.start

        def start(pane, session, round_no, extra):
            calls.append(list(extra))
            if len(calls) == 1:
                raise RuntimeError("no strong model")
            return real(pane, session, round_no, extra)

        herdr.start = start
        sup = rs.Supervisor(STRONG, (), herdr)
        sup.t = rs.Tracker(diagnosing=True, stuck=True, diagnose_reason="x")
        self.begin(sup, 1)
        self.assertEqual([c[-2:] for c in calls],
                         [["--model", "claude-fable-5-2"], ["--model", "claude-opus-5-5"]])

    def test_the_round_prompt_names_the_models_for_lanes_and_reviews(self):
        same = rs.config_from({"supervisor": {"strong_model": "claude-opus-5-5"}})
        differ = STRONG
        for cfg in (same, differ):  # with a consult model listed there is one way to it (D-128)
            text = rs.round_prompt(rs.ROUND_PROMPT, 3, cfg)
            self.assertIn("loop_models.py run claude --role increment -- -p", text)
            self.assertIn("The strong model (through the fable-consult agent only)", text)
            self.assertNotIn("Agent tool model", text)
            self.assertIn("never for reviews", text)
        with mock.patch.object(rs, "CONFIG", {}):  # no table: the Agent parameter, as before
            text = rs.round_prompt(rs.ROUND_PROMPT, 3, same)
            self.assertIn('Agent tool model "opus"', text)
            self.assertIn("at present also the default model", text)
            text = rs.round_prompt(rs.ROUND_PROMPT, 3, differ)
            self.assertNotIn("at present also the default model", text)
            self.assertIn('Agent tool model "fable"', text)

    def test_invalid_strong_model_warns_once_and_uses_the_default(self):
        for bad in (5, ["m"], "", "  "):
            rs._WARNED.clear()
            with self.subTest(value=bad), mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
                cfg = rs.config_from({"supervisor": {"strong_model": bad}})
                self.assertEqual(cfg.strong_model, "")
                lines = err.getvalue().splitlines()
                self.assertEqual(len(lines), 1)
                self.assertIn("strong_model", lines[0])
        with mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
            rs.config_from({"supervisor": {}})
            rs.config_from({"supervisor": {"strong_model": "claude-opus-5-5"}})
        self.assertEqual(err.getvalue(), "")

    def test_non_table_supervisor_section_is_empty_with_one_warning(self):
        import io
        rs._WARNED.clear()
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            names = rs.repo_names(Path("/x/My Repo"), {"supervisor": "x"})
            cfg = rs.config_from({"supervisor": "x"})
            self.assertEqual(rs.supervisor_section({"supervisor": ["a"]}), {})
        self.assertEqual(names["slug"], "my-repo")
        self.assertEqual(cfg.strong_model, "")
        lines = err.getvalue().splitlines()
        self.assertEqual(len(lines), 2)  # one per distinct bad value, never repeated
        self.assertIn("[supervisor]", lines[0])

    def test_invalid_permission_mode_warns_once_and_uses_auto(self):
        import io
        for bad in (5, "", "   "):
            rs._WARNED.clear()
            with self.subTest(value=bad), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                cfg = {"supervisor": {"permission_mode": bad}}
                self.assertEqual(rs.permission_args(cfg), ("--permission-mode", "auto"))
                self.assertEqual(rs.permission_args(cfg), ("--permission-mode", "auto"))
                lines = err.getvalue().splitlines()
                self.assertEqual(len(lines), 1)
                self.assertIn("permission_mode", lines[0])
                self.assertIn("must be a non-blank string", lines[0])
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            cfg = {"supervisor": {"permission_mode": "acceptEdits"}}
            self.assertEqual(rs.permission_args(cfg), ("--permission-mode", "acceptEdits"))
            self.assertEqual(rs.permission_args({}), ("--permission-mode", "auto"))
            self.assertEqual(rs.permission_args({"supervisor": {"permission_mode": "auto"}}), ("--permission-mode", "auto"))
            padded = {"supervisor": {"permission_mode": " auto "}}
            self.assertEqual(rs.permission_args(padded), ("--permission-mode", "auto"))
        self.assertEqual(err.getvalue(), "")

    def test_strong_model_warning_prints_once_per_process(self):
        import io
        rs._WARNED.clear()
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            rs.config_from({"supervisor": {"strong_model": 5}})
            rs.config_from({"supervisor": {"strong_model": 5}})
        self.assertEqual(len(err.getvalue().splitlines()), 1)

    def test_main_starts_a_stuck_round_with_the_configured_strong_model(self):
        (self.tmp / ".agent").mkdir()
        (self.tmp / ".agent/config.toml").write_text('[supervisor]\nstrong_model = "claude-opus-5-5"\n')
        sent, started = [], []
        herdr = self.launcher(sent, started)
        test = self

        def one_round(sup, *, allow_other):
            sup.t = rs.Tracker(diagnosing=True, stuck=True, diagnose_reason="x")
            test.begin(sup, 1)

        with mock.patch.object(rs, "Herdr", lambda *a, **k: herdr), mock.patch.object(
            rs.Supervisor, "run", one_round
        ):
            self.assertEqual(rs.main(["run"]), 0)
        self.assertIn("DIAGNOSING ROUND", sent[0])
        self.assertEqual(started[0][-2:], ["--model", "claude-opus-5-5"])

    def open_round(self, started):
        (self.tmp / "current.json").write_text(json.dumps({"round": 7, "started": started}))

    def test_failed_probe_counts_as_no_change(self):
        self.assertIsNone(rs.fingerprint(lambda _cmd, _t: (1, "")))

    def test_a_round_ledger_write_counts_as_outward_progress(self):
        ledger = self.tmp / ".agent-runs" / "R1" / "round.json"
        ledger.parent.mkdir(parents=True)
        ledger.write_text("{}")
        probe = lambda _cmd, _t: (0, "abc\trefs/heads/main")  # noqa: E731
        before = rs.fingerprint(probe)
        os.utime(ledger, ns=(1, 1))
        self.assertNotEqual(rs.fingerprint(probe), before)

    def test_main_is_probed_on_the_configured_branch(self):
        calls = []
        rs.main_sha(lambda cmd, _t: calls.append(list(cmd)) or (0, "abc\tref"))
        self.assertEqual(calls[0][-1], f"refs/heads/{rs.BRANCH}")
        (self.tmp / ".agent").mkdir()
        (self.tmp / ".agent/config.toml").write_text(
            '[project]\ndefault_branch = "trunk"\n[supervisor]\npermission_mode = "default"\n'
        )
        config = rs.project_config(self.tmp)
        self.assertEqual(config["project"]["default_branch"], "trunk")
        self.assertEqual(config["supervisor"]["permission_mode"], "default")
        self.assertEqual(rs.project_config(self.tmp / "missing"), {})

    def test_invalid_utf8_project_config_is_treated_as_missing(self):
        (self.tmp / ".agent").mkdir()
        (self.tmp / ".agent/config.toml").write_bytes(b"\xff\xfe")
        self.assertEqual(rs.project_config(self.tmp), {})

    def test_a_note_must_be_a_tldr_and_open_items_need_a_ref(self):
        self.assertEqual(rs.note("result", "x" * (rs.NOTE_MAX + 1), "", ""), 2)
        self.assertEqual(rs.note("open", "needs a ruling", "", ""), 2)
        self.assertEqual(rs.read_news(), [])

    def test_owed_items_stay_listed_until_closed(self):
        self.assertEqual(rs.note("open", "Rule on TASK-1", "TASK-1", ""), 0)
        self.assertEqual(rs.note("open", "Rule on TASK-2", "TASK-2", ""), 0)
        self.assertEqual(rs.note(None, "", "", "TASK-1"), 0)
        self.assertEqual([i["ref"] for i in rs.open_items(rs.read_news())], ["TASK-2"])

    def test_deadline_requests_a_stop_only_once_reached(self):
        self.assertFalse(rs.stop_requested())
        rs.set_deadline("1h30m")
        self.assertFalse(rs.stop_requested(rs.time.time() + 5000))
        self.assertTrue(rs.stop_requested(rs.time.time() + 5500))
        with self.assertRaises(ValueError):
            rs.parse_duration("soon")

    def test_preflight_refuses_without_its_own_workspace(self):
        sup = rs.Supervisor(CFG, (), FakeHerdr([]))
        with mock.patch.dict(os.environ, {"HERDR_ENV": "1", "HERDR_WORKSPACE_ID": ""}):
            with self.assertRaises(SystemExit):
                sup.preflight(allow_other=False)

    def test_preflight_refuses_another_working_session(self):
        env = {"HERDR_ENV": "1", "HERDR_PANE_ID": "me", "HERDR_WORKSPACE_ID": "w1"}
        other = {"agent": "claude", "cwd": str(rs.ROOT), "pane_id": "p1", "agent_status": "working"}
        sup = rs.Supervisor(CFG, (), FakeHerdr([other]))
        with mock.patch.dict(os.environ, env):
            with self.assertRaises(SystemExit):
                sup.preflight(allow_other=False)
            sup.preflight(allow_other=True)

    def test_complete_requires_a_handoff_from_this_round(self):
        self.open_round(2_000_000_000.0)  # after any file written now
        (self.tmp / "HANDOFF.md").write_text("x")
        self.assertEqual(rs.complete("continue", "", lambda _c, _t: (0, "")), 1)
        self.assertFalse((self.tmp / "complete.json").exists())

    def test_complete_records_a_wait_with_its_cause_and_time(self):
        self.open_round(1.0)
        (self.tmp / "HANDOFF.md").write_text("x")
        ok = lambda _c, _t: (0, "")  # noqa: E731
        self.assertEqual(rs.complete("wait", "codex limit", ok), 2)  # a wait needs a cause
        self.assertEqual(
            rs.complete("wait", "codex limit", ok, cause="executor-limit", until="2026-11-30T08:24:00Z"), 0
        )
        sentinel = rs.read_sentinel(7)
        self.assertEqual((sentinel["outcome"], sentinel["cause"]), ("wait", "executor-limit"))
        self.assertGreater(sentinel["until"], 1_700_000_000)

    def test_complete_refuses_a_halt_without_a_cause_and_a_bad_until(self):
        self.open_round(1.0)
        (self.tmp / "HANDOFF.md").write_text("x")
        ok = lambda _c, _t: (0, "")  # noqa: E731
        self.assertEqual(rs.complete("halt", "why", ok), 2)
        self.assertEqual(rs.complete("wait", "why", ok, cause="c", until="not-a-time"), 2)
        self.assertEqual(rs.complete("halt", "why", ok, cause="tool-broken"), 0)

    def test_complete_validates_with_round_py_and_records_the_round(self):
        self.open_round(1.0)
        (self.tmp / "HANDOFF.md").write_text("x")
        calls = []
        self.assertEqual(rs.complete("continue", "", lambda _c, _t: (1, "bad")), 1)
        ok = lambda cmd, _t: calls.append(list(cmd)) or (0, "")  # noqa: E731
        self.assertEqual(rs.complete("continue", "", ok), 0)
        self.assertEqual(Path(calls[0][1]).name, "round.py")
        self.assertEqual(calls[0][2], "check-handoff")
        sentinel = rs.read_sentinel(7)
        self.assertEqual(sentinel["outcome"], "continue")
        self.assertIsNone(rs.read_sentinel(8))

    def test_the_real_round_py_rejects_the_unfilled_template(self):
        self.open_round(1.0)
        (self.tmp / "HANDOFF.md").write_text((ROOT / "templates/handoff.md").read_text())
        self.assertEqual(rs.complete("continue", ""), 1)


GQ_BUSY = """GPUs:
  0  NVIDIA GeForce RTX 3090      4.2/24 GB  util  39%  core 47°C  hotspot 68°C  VRAM 68°C
  1  NVIDIA GeForce RTX 3090      4.2/24 GB  util  47%  core 66°C  hotspot 79°C  VRAM 82°C
  ! GPU 3 is PAUSED, no new leases: overheating (90 C core, fan at 100%) until its cooling is fixed
llama-swap models: none loaded
Leases (5 active):
  2a3818b563  granted  example-project-lane-0001/dev    gpu.a2000#4:2GB              until 12:42 (3h09m left)
              note: example-project L0001 (R1/A1) a made-up simulation run
  3cfa7ec101  granted  r313-a309/dev                    gpu.3090#0 cpu:8             until 11:33 (2h00m left)
              note: embed-write R313/A309 MV-47 smoke and fit
  834d230d4e  queued   example-b/dev                    cpu:4                        #2 in queue, predicted start 09:36, needs 8m
              note: example-b: made-up unit tests
  ff6eb304db  granted  r313-a316/dev                    gpu.3090#1 cpu:4             until 10:33 (1h00m left)
              note: embed-write R313/A316 MV-36 extra seeds 36004 to 36008
  069ab99b17  queued   r313-a320/dev                    gpu.3090#0 cpu:4             #6 in queue, predicted start 11:33, needs 1h10m
              note: embed-write R313/A320 MV-36 extra seeds 36019 to 36023
"""  # recorded from `gq status` on 2026-12-14, shortened to five leases, other projects made up
GQ_C0 = "r313-a316/dev                    gpu.3090#1"  # the one lease of ours on c0 above


class QueueCheckTests(unittest.TestCase):
    """D-102: a round does not end with no job of ours on c0 or c2. Never calls the real broker."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for name, value in (("STATE", self.tmp), ("ROOT", self.tmp),
                            ("NAMES", {**rs.NAMES, "slug": "embed-write"})):
            patcher = mock.patch.object(rs, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        (self.tmp / "current.json").write_text(
            json.dumps({"round": 7, "session": "s", "tab": "t", "started": 1.0}))
        (self.tmp / "HANDOFF.md").write_text("x")

    def complete(self, gq, outcome="continue", rc=0, **kw):
        """rc of `complete` with `gq status` answering (rc, gq); output in self.err.

        With gq None the command at rs.GQ, which the test replaces, is really run.
        """
        calls = []  # checked below: the queue check catches what is raised in here

        def run(cmd, timeout):
            if cmd[0] == rs.GQ:
                calls.append((*cmd[1:], timeout))
                return (rc, gq) if isinstance(gq, str) else rs._run(cmd, timeout)
            if cmd[0] == "git":
                return 0, "worktree /work/embed-write\nHEAD 1\n\nworktree /w/r313-a306\nHEAD 2\n"
            return 0, ""

        if outcome != "continue":
            kw = {"cause": "c", **kw}
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            got = rs.complete(outcome, "why" if outcome != "continue" else "", run, **kw)
        self.err = err.getvalue()
        self.asked = len(calls)
        self.assertLessEqual(set(calls), {("status", 30)})  # a broker that hangs is cut off
        return got

    def issues(self):
        return [e["text"] for e in rs.read_news() if e["kind"] == "issue"]

    def done(self):
        return (self.tmp / "complete.json").exists()

    def test_both_cards_busy_passes_with_the_sentinel_a_running_supervisor_knows(self):
        self.assertEqual(self.complete(GQ_BUSY), 0)
        self.assertEqual((self.asked, self.issues(), self.err), (1, [], ""))
        self.assertEqual(set(rs.read_sentinel(7)), {"round", "outcome", "reason", "at"})

    def test_an_empty_card_refuses_with_one_note_and_says_what_to_do(self):
        text = GQ_BUSY.replace(GQ_C0, GQ_C0.replace("3090#1", "a2000#2"))
        for outcome in ("continue", "wait", "continue"):  # a repeat posts nothing new
            self.assertEqual(self.complete(text, outcome), 1)
        self.assertFalse(self.done())
        self.assertEqual(len(self.issues()), 1)
        self.assertRegex(self.issues()[0], r"(?i)^queue empty on c0\b")
        for part in ("c0", "gq run", "--queue-empty-reason"):
            self.assertIn(part, self.err)
        self.assertEqual(self.complete(GQ_BUSY), 0)  # a job was queued

    def test_no_leases_at_all_names_both_cards(self):
        self.assertEqual(self.complete("GPUs:\nLeases: none active\n"), 1)
        self.assertEqual(len(self.issues()), 2)
        self.assertIn("c0", self.issues()[0])
        self.assertIn("c2", self.issues()[1])

    def test_a_queued_lease_counts(self):
        only_queued = GQ_BUSY.replace("gpu.3090#0 cpu:8 ", "cpu:8            ")
        self.assertEqual(self.complete(only_queued), 0)

    def test_another_projects_lease_does_not_count(self):
        text = GQ_BUSY.replace("r313-a316/", "otherproj/").replace(
            "embed-write R313/A316", "otherproj for embed-write")
        self.assertEqual(self.complete(text), 1)
        self.assertEqual(len(self.issues()), 1)

    def test_a_lane_worktree_counts_without_the_note_prefix(self):
        # 2026-12-14: MV-37 held c0 all morning under notes beginning "MV-37 R313/A306"
        text = GQ_BUSY.replace("r313-a316/", "r313-a306/").replace(
            "embed-write R313/A316", "MV-37 R313/A306")
        self.assertEqual(self.complete(text), 0)

    def test_claims_name_their_card(self):
        for claims, cards in {
            "llm=c0.gemma-26b": {"c0"}, "llm=c2.inkling-2-mini": {"c2"},
            "gpu.3090#1:6GB": {"c0"}, "llm=gemma-26b->c0.gemma-26b": {"c0"},
            "gpu.3090:2": {"c0", "c2"}, "gpu.a2000#4:2GB cpu:4": set(),
        }.items():
            text = ("Leases (1 active):\n  ab  granted  embed-write/dev  "
                    f"{claims}   until 10:33 (1h00m left)\n")
            self.assertEqual({"c0", "c2"} - set(rs.empty_cards(text, set())), cards, claims)

    def test_a_lease_without_a_card_fills_one_empty_card(self):
        for claim in ("gpu.3090:1", "gpu.3090", "llm=gemma-26b"):
            free = ("  {}  queued   embed-write/dev  " + claim +
                    "   #? in queue, predicted start ?, needs 8m\n")
            one = "Leases (1 active):\n" + free.format("ab")
            two = "Leases (2 active):\n" + free.format("ab") + free.format("cd")
            self.assertEqual(len(rs.empty_cards(one, set())), 1, claim)
            self.assertEqual(rs.empty_cards(two, set()), [], claim)

    def test_the_option_passes_and_its_reason_is_in_the_note(self):
        text = GQ_BUSY.replace(GQ_C0, GQ_C0.replace("3090#1", "a2000#2"))
        self.assertEqual(self.complete(text, queue_empty_reason="  "), 1)
        self.assertEqual(self.complete(text, queue_empty_reason="x" * 140), 2)
        self.assertFalse(self.done())
        for _ in range(2):
            self.assertEqual(self.complete(text, queue_empty_reason="MV-42 awaits review"), 0)
        told = [t for t in self.issues() if "MV-42 awaits review" in t]
        self.assertEqual(len(told), 1)
        self.assertIn("c0", told[0])
        self.assertLessEqual(len(told[0]), rs.NOTE_MAX)
        self.assertTrue(self.done())

    def test_the_command_line_passes_the_option(self):
        with mock.patch.object(rs, "complete", return_value=0) as called:
            rs.main(["complete", "--outcome", "continue", "--queue-empty-reason", "r"])
        self.assertEqual(called.call_args.kwargs["queue_empty_reason"], "r")

    def test_a_broker_down_or_an_unreadable_answer_warns_and_passes(self):
        for rc, text in ((1, "gq: broker unreachable"), (0, ""), (0, "something new"),
                         (0, GQ_BUSY.replace("(5 active)", "(6 active)"))):
            self.assertEqual(self.complete(text, rc=rc), 0)
            self.assertIn("warning", self.err)
            self.assertEqual(self.issues(), [])

    def test_gq_output_that_is_no_text_warns_and_passes(self):
        fake = self.tmp / "gq"
        fake.write_text("#!/bin/sh\nprintf '\\377\\376'\n")
        fake.chmod(0o755)
        with mock.patch.object(rs, "GQ", str(fake)):
            self.assertEqual(self.complete(None), 0)
        self.assertIn("warning", self.err)
        self.assertEqual((self.asked, self.issues(), self.done()), (1, [], True))

    def test_a_news_line_that_is_no_object_warns_and_passes(self):
        for line in ("5", "null", '["issue"]', '"issue"'):
            (self.tmp / "news.jsonl").write_text(line + "\n")
            (self.tmp / "complete.json").unlink(missing_ok=True)
            self.assertEqual(self.complete("Leases: none active\n"), 0, line)
            self.assertIn("warning", self.err)
            self.assertTrue(self.done())

    def test_a_note_of_an_earlier_round_does_not_stop_this_rounds(self):
        for number in (7, 8):
            (self.tmp / "current.json").write_text(json.dumps({"round": number, "started": 1.0}))
            self.assertEqual(self.complete("Leases: none active\n"), 1)
        self.assertEqual([e["round"] for e in rs.read_news()], [7, 7, 8, 8])

    def test_the_note_prefix_ends_at_a_word_boundary(self):
        for name, ours in (("embed-write", True), ("Embed-Write:", True),
                           ("embed-writer", False), ("embed-write2", False)):
            text = GQ_BUSY.replace("note: embed-write R313/A316", f"note: {name} R313/A316")
            self.assertEqual(rs.empty_cards(text, set()), [] if ours else ["c0"], name)

    def test_the_recorded_text_names_no_other_project(self):
        for lease in rs.LEASE_RE.finditer(GQ_BUSY):
            if not lease["note"].startswith("embed-write "):
                self.assertTrue(lease["holder"].startswith("example-"), lease["holder"])
                self.assertTrue(lease["note"].startswith("example-"), lease["note"])

    def test_halt_is_never_refused(self):
        self.assertEqual(self.complete("Leases: none active\n", "halt"), 0)
        self.assertEqual((self.asked, self.issues()), (0, []))

    def test_the_round_prompt_tells_of_the_check(self):
        prompt = rs.round_prompt(rs.ROUND_PROMPT, 1, CFG)
        self.assertIn("--queue-empty-reason", prompt)


class HerdrTests(unittest.TestCase):
    def test_ending_a_round_closes_only_its_own_tab(self):
        herdr = FakeHerdr([{"name": rs.LANE_PREFIX + "task1", "agent": "claude", "tab_id": "t11"}])
        sup = rs.Supervisor(CFG, (), herdr)
        sup.tab = "t99"
        with mock.patch.object(rs.time, "sleep", lambda _s: None):
            sup.end_session()
        self.assertEqual(herdr.closed, ["t99"])

    def test_supervised_sessions_get_the_permission_mode_then_extra_args(self):
        calls = []

        def record(cmd, _timeout):
            calls.append(list(cmd))
            return 0, '{"result": {}}'

        sup = rs.Supervisor(CFG, ("--verbose",), rs.Herdr(record))
        sup.herdr.start("p9", "uuid", 1, sup.extra)
        self.assertEqual(calls[0][-3:], [*rs.PERMISSION_ARGS, "--verbose"])

    def test_the_orchestrator_tab_inherits_the_supervised_root(self):
        calls = []

        def record(cmd, _timeout):
            calls.append(list(cmd))
            return 0, '{"result": {"tab": {"tab_id": "t"}, "root_pane": {"pane_id": "p"}}}'

        self.assertEqual(rs.Herdr(record).new_tab(), ("t", "p"))
        self.assertIn(f"ROUND_SUPERVISOR_ROOT={rs.ROOT}", calls[0])


class RepoNameTests(unittest.TestCase):
    """Herdr names are global, so two repos' loops must never share one."""

    def setUp(self):
        rs._WARNED.clear()  # warn_once state must not leak between tests

    def test_non_table_project_section_uses_default_branch(self):
        import io
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            section = rs.project_section({"project": "x"})
        self.assertEqual(section.get("default_branch", "main"), "main")
        self.assertIn("[project]", err.getvalue())
        self.assertEqual(rs.project_section({"project": {"default_branch": "dev"}}),
                         {"default_branch": "dev"})

    def test_names_carry_the_repo_slug(self):
        names = rs.repo_names(Path("/work/My Repo.v2"), {})
        self.assertEqual(names["slug"], "my-repo-v2")
        self.assertEqual(names["agent"], "round-planner-my-repo-v2")
        self.assertEqual(names["loop_tab"], "round-loop-my-repo-v2")
        self.assertEqual(names["lane_prefix"], "live-my-repo-v2-")

    def test_config_name_overrides_the_directory(self):
        names = rs.repo_names(Path("/work/checkout"), {"supervisor": {"name": "Alpha"}})
        self.assertEqual(names["agent"], "round-planner-alpha")

    def test_two_repos_get_distinct_names(self):
        a, b = (rs.repo_names(Path(f"/work/{n}"), {}) for n in ("alpha", "beta"))
        self.assertTrue(all(a[k] != b[k] for k in ("agent", "loop_tab", "lane_prefix")))

    def test_dashboard_lists_only_this_repos_lanes(self):
        mine = {"name": rs.LANE_PREFIX + "task1", "agent_status": "working"}
        other = {"name": "live-otherrepo-task1", "agent_status": "working"}
        view = rs.gather_view(FakeHerdr([mine, other]))
        self.assertEqual(view["lanes"], [(mine["name"], "working")])

    def test_round_prompt_names_lanes_with_the_repo_prefix(self):
        prompt = rs.round_prompt(rs.ROUND_PROMPT, 1, CFG)
        self.assertIn(rs.LANE_PREFIX + "r<N>-a<M>", prompt)
        self.assertIn('--cwd <lane worktree> --label', prompt)
        self.assertIn('loop_models.py run claude --role increment -- -p <flags> -- "', prompt)
        self.assertIn("lane_cleanup.py --go --sweep", prompt)

    def test_round_prompt_says_to_wait_when_only_running_lanes_remain(self):
        # R265/D-012: three quick `continue` rounds with a healthy lane tripped the breaker
        prompt = rs.round_prompt(rs.ROUND_PROMPT, 1, CFG)
        self.assertIn("--outcome wait --cause lane-running", prompt)
        self.assertIn("complete --outcome continue", prompt)

    def test_never_adopts_another_checkouts_planner(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        state = Path(tmp.name)
        (state / "current.json").write_text(
            json.dumps({"round": 2, "session": "s", "tab": "t", "started": 1.0})
        )
        foreign = {"name": rs.AGENT, "cwd": "/somewhere/else"}
        with mock.patch.object(rs, "STATE", state):
            with self.assertRaises(SystemExit):
                rs.Supervisor(CFG, (), FakeHerdr([foreign])).adopt()
            own = {"name": rs.AGENT, "cwd": str(rs.ROOT)}
            self.assertTrue(rs.Supervisor(CFG, (), FakeHerdr([own])).adopt())


class WorkspaceTests(unittest.TestCase):
    """Tabs land in the supervisor's own workspace, never whichever one is focused."""

    def record(self):
        calls = []

        def run(cmd, _timeout):
            calls.append(list(cmd))
            return 0, json.dumps({"result": {
                "tab": {"tab_id": "t"}, "root_pane": {"pane_id": "p"}, "pane": {"pane_id": "q"},
            }})  # fmt: skip

        return calls, run

    def test_planner_tab_lands_in_the_supervisors_workspace(self):
        calls, run = self.record()
        with mock.patch.dict(os.environ, {"HERDR_WORKSPACE_ID": "w1D"}):
            rs.Herdr(run).new_tab()
        create = calls[0]
        self.assertEqual(create[:3], ["herdr", "tab", "create"])
        self.assertEqual(create[create.index("--workspace") + 1], "w1D")

    def test_up_opens_the_loop_tab_in_the_supervisors_workspace(self):
        calls, run = self.record()
        with mock.patch.dict(os.environ, {"HERDR_WORKSPACE_ID": "w1D"}), mock.patch.object(
            rs.time, "sleep", lambda _s: None
        ):
            rs.up([], rs.Herdr(run))
        create = next(c for c in calls if c[1:3] == ["tab", "create"])
        self.assertEqual(create[create.index("--workspace") + 1], "w1D")

    def test_round_prompt_forbids_lane_workspaces(self):
        prompt = rs.round_prompt(rs.ROUND_PROMPT, 1, CFG)
        self.assertIn("never create a Herdr workspace", prompt)


class DashboardTests(unittest.TestCase):
    @staticmethod
    def view(news):
        return {
            "now": T0, "phase": ("RUNNING", ""), "round": 3, "started": T0 - 600,
            "deadline": None, "lanes": [(rs.LANE_PREFIX + "task1", "idle")], "news": news,
        }  # fmt: skip

    def test_render_fits_the_screen_keeps_status_and_scrolls_the_news(self):
        news = [
            {"at": T0 - i, "round": 3, "kind": "result", "text": f"item {i}", "ref": ""}
            for i in reversed(range(50))  # the file is append-only, oldest first
        ]
        first = rs.render(self.view(news), 80, 24, 0)
        self.assertEqual(len(first), 24)
        self.assertIn("RUNNING", first[0])
        self.assertIn("item 0", "".join(first))
        scrolled = "".join(rs.render(self.view(news), 80, 24, 30))
        self.assertIn("RUNNING", scrolled)
        self.assertIn("item 30", scrolled)
        self.assertNotIn("item 0 ", scrolled)

    def test_stage_is_shown_in_the_header_not_the_feed(self):
        stage = {"at": T0, "round": 3, "kind": "stage", "text": "merge-round", "ref": ""}
        lines = rs.render(self.view([stage]), 80, 24, 0)
        self.assertIn("merge-round", lines[0])
        self.assertNotIn("merge-round", "".join(lines[1:]))

class UsageLimitTests(unittest.TestCase):
    def test_blocked_activity_cannot_extend_limited_round_forever(self):
        t = tracker()
        rs.decide(CFG, t, obs(0, activity=T0 - 600, limited=True, limit_until=T0))
        rs.decide(CFG, t, obs(CFG.limit_margin_s, activity=T0 - 600, limited=True))
        rs.decide(CFG, t, obs(CFG.limit_margin_s + 1, limited=True, status='blocked'))
        a = rs.decide(CFG, t, obs(CFG.round_cap_s + CFG.limit_margin_s + 1,
                                 limited=True, status='blocked'))
        self.assertEqual(a.kind, 'recycle')

    def test_post_recovery_silence_cannot_get_a_second_nudge(self):
        t = tracker()
        rs.decide(CFG, t, obs(0, activity=T0 - 600, limited=True, limit_until=T0))
        rs.decide(CFG, t, obs(CFG.limit_margin_s, activity=T0 - 600, limited=True))
        resumed = CFG.limit_margin_s + 1
        rs.decide(CFG, t, obs(resumed))
        a = rs.decide(CFG, t, obs(resumed + CFG.silence_s, activity=T0 + resumed))
        self.assertEqual(a.kind, 'recycle')

    def test_transcript_activity_refunds_limited_recycle_exemption(self):
        t = tracker(had_limit=True)
        rs.after_round(CFG, t, recycled=True, main_sha='')
        rs.decide(CFG, t, obs(CFG.settle_s + 1))
        t.had_limit = True
        self.assertIsNone(rs.after_round(CFG, t, recycled=True, main_sha=''))
        self.assertEqual(t.recycles, 0)

    def test_launch_and_nudge_writes_do_not_refund_limited_recycle(self):
        # A limited session still writes its opening prompt and the nudge, each with
        # an error reply. Those writes are not work: a stuck screen must reach the breaker.
        t = tracker()
        outcomes = []
        for _ in range(3):
            t = tracker(recycles=t.recycles, limited_recycle=t.limited_recycle)
            activity = T0 + 20
            for elapsed in range(0, 5 * 86400, CFG.poll_s):
                a = rs.decide(CFG, t, obs(elapsed, status='blocked', activity=activity,
                                         limited=True, limit_visible=True, limit_until=T0))
                if a.kind == 'nudge_limit':
                    activity = T0 + elapsed + 20
                if a.kind == 'recycle':
                    break
            self.assertEqual(a.kind, 'recycle')
            outcomes.append(rs.after_round(CFG, t, recycled=True, main_sha=''))
        self.assertEqual(outcomes[:2], [None, None])
        self.assertEqual((outcomes[2].kind, outcomes[2].cause), ('diagnose', 'recycled'))

    def test_first_seen_time_is_pinned_before_silence_threshold(self):
        now = self.stamp('2026-12-04T16:00:00')
        with tempfile.TemporaryDirectory() as tmp:
            h = mock.Mock()
            h.agent.return_value = {'agent_status': 'blocked'}
            h.screen.return_value = "You've hit your limit · resets 3pm"
            sup = rs.Supervisor(CFG, [], herdr=h)
            sup.t = tracker(started=now)
            with mock.patch.object(rs, 'STATE', Path(tmp)), \
                 mock.patch.object(rs, 'newest_activity', return_value=now):
                first = sup.observe(now)
                h.screen.return_value = "ordinary screen"
                sup.observe(now + 3600)
                h.screen.return_value = "You've hit your limit · resets 3pm"
                later = sup.observe(now + 12 * 3600)
            self.assertTrue(first.limit_visible)
            self.assertFalse(first.limited)
            self.assertIsNone(later.limit_until)

    def test_five_day_step_replay_has_at_most_five_news_lines(self):
        now = self.stamp('2026-12-04T14:00:10')
        with tempfile.TemporaryDirectory() as tmp:
            h = mock.Mock()
            h.agent.return_value = {'agent_status': 'blocked'}
            h.screen.return_value = "You've hit your weekly limit · resets Dec 4, 2pm (UTC)"
            sup = rs.Supervisor(CFG, [], herdr=h)
            sup.t = tracker(started=now, last_progress=now)
            ended = None
            with mock.patch.object(rs, 'STATE', Path(tmp)), \
                 mock.patch.object(rs, 'newest_activity', return_value=now - 600) as activity, \
                 mock.patch.object(sup, 'refresh_progress'), \
                 mock.patch.object(sup, 'end_session', side_effect=RuntimeError('recycled')), \
                 mock.patch.object(rs, 'news') as news, \
                 mock.patch.object(rs, 'log'), \
                 mock.patch.object(rs.time, 'time') as clock:
                for elapsed in range(0, 5 * 86400, CFG.poll_s):
                    if ended is not None:
                        continue
                    clock.return_value = now + elapsed
                    try:
                        sup.step()
                    except RuntimeError as exc:
                        self.assertEqual(str(exc), 'recycled')
                        ended = elapsed
                    if h.prompt.call_count == 1 and activity.return_value < now:
                        activity.return_value = now + elapsed + 1
                self.assertIsNotNone(ended)
                self.assertLessEqual(ended, CFG.limit_max_s + CFG.limit_margin_s + CFG.poll_s * 7)
                h.prompt.assert_called_once()
                h.keys.assert_not_called()
                self.assertEqual(news.call_count, 5)
                for call in news.call_args_list:
                    self.assertFalse(limit_on_screen(call.args[1], now)[0])

    def test_new_future_notice_after_nudge_waits_then_recycles(self):
        now = self.stamp('2026-12-04T14:00:10')
        t = tracker(started=now, last_progress=now)
        old = "You've hit your weekly limit · resets Dec 4, 2pm (UTC)"
        limited, until = limit_on_screen(old, now)
        rs.decide(CFG, t, rs.Observation(now, 'blocked', None, now - 600, limited, until))
        a = rs.decide(CFG, t, rs.Observation(now + 120, 'blocked', None, now - 600, limited, until))
        self.assertEqual(a.kind, 'nudge_limit')
        activity = now + 121
        rs.decide(CFG, t, rs.Observation(activity, 'blocked', None, activity, True, until))
        new = old + "\nYou've hit your session limit · resets 7pm (UTC)"
        limited, until = limit_on_screen(new, activity)
        reset = self.stamp('2026-12-04T19:00:00') + CFG.limit_margin_s
        for stamp in range(int(activity + CFG.poll_s * 5), int(reset), CFG.poll_s):
            a = rs.decide(CFG, t, rs.Observation(stamp, 'blocked', None, activity, limited, until))
            self.assertEqual(a.kind, 'wait')
            self.assertEqual(a.until, reset)
        a = rs.decide(CFG, t, rs.Observation(reset, 'blocked', None, activity, limited, until))
        self.assertEqual(a.kind, 'recycle')

    def test_bottom_notice_owns_reset(self):
        now = self.stamp('2026-12-04T16:00:00')
        for old in ("You've hit your weekly limit · resets Dec 4, 2pm (UTC)",
                    "You've hit your session limit · resets 3pm (UTC)"):
            screen = old + "\nYou've hit your session limit · resets 8pm (UTC)"
            limited, until = limit_on_screen(screen, now)
            self.assertEqual((limited, until), (True, self.stamp('2026-12-04T20:00:00')))
            t = tracker(started=now, last_progress=now)
            nudges = 0
            for elapsed in range(0, 5 * 3600, CFG.poll_s):
                a = rs.decide(CFG, t, rs.Observation(now + elapsed, 'blocked', None,
                                                   now - 600, limited, until))
                nudges += a.kind == 'nudge_limit'
                if elapsed < 4 * 3600 + CFG.limit_margin_s:
                    self.assertEqual(a.kind, 'wait')
                if a.kind == 'recycle':
                    break
            self.assertEqual(nudges, 1)
            self.assertEqual(a.kind, 'recycle')

    def test_bare_prose_does_not_hide_dialog(self):
        for screen in ('gh: API rate limited', 'recursion limit reached',
                       'Usage limit: waiting until tomorrow', 'Usage limit: wait ended'):
            limited, until = limit_on_screen(screen, T0)
            self.assertFalse(limited, screen)
            t = tracker()
            rs.decide(CFG, t, obs(0, status='blocked', activity=T0 - 600,
                                 limited=limited, limit_until=until))
            self.assertEqual(rs.decide(CFG, t, obs(CFG.blocked_s, status='blocked',
                             activity=T0 - 600, limited=limited)).kind, 'deny')

    def test_fresh_limit_never_gets_escape(self):
        cfg = rs.dataclasses.replace(CFG, blocked_s=1)
        t = tracker()
        for elapsed in range(0, cfg.poll_s * 5 + 2):
            a = rs.decide(cfg, t, obs(elapsed, status='blocked', activity=T0, limited=True))
            self.assertEqual(a.kind, 'wait')

    def test_reset_typography(self):
        now = self.stamp('2026-12-04T12:00:00')
        for text in ('resets at 2pm (UTC).', 'resets 2pm (UTC) |',
                     'resets Dec 4,\n 2pm (UTC)', 'resets Dec 4,  |\n| 2pm (UTC) |',
                     'resets Dec 4,  │\n│ 2pm (UTC) │'):
            self.assertEqual(limit_on_screen("You've hit your limit · " + text, now),
                             (True, self.stamp('2026-12-04T14:00:00')))

    def test_stale_time_only_falls_back_unless_next_is_close(self):
        screen = "You've hit your limit · resets 3pm"
        self.assertEqual(limit_on_screen(screen, self.stamp('2026-12-04T16:00:00')),
                         (True, None))
        self.assertEqual(limit_on_screen(screen, self.stamp('2026-12-04T23:00:00')),
                         (True, self.stamp('2026-12-05T15:00:00')))
        self.assertEqual(limit_on_screen(screen, self.stamp('2026-12-05T04:00:00')),
                         (True, self.stamp('2026-12-05T15:00:00')))

    def test_five_days_stale_blocked_screen_ends_round(self):
        # The free nudge writes a transcript; then the same stale screen returns.
        now = self.stamp('2026-12-04T14:00:10')
        t = tracker(started=now, last_progress=now)
        activity = now - 600
        nudges = transitions = 0
        ended = None
        for elapsed in range(0, 5 * 86400, CFG.poll_s):
            if ended is not None:
                continue  # never poll an ended round
            limited, until = limit_on_screen(
                "You've hit your weekly limit · resets Dec 4, 2pm (UTC)", now + elapsed)
            waiting = t.limited_since is not None
            a = rs.decide(CFG, t, rs.Observation(now + elapsed, 'blocked', None,
                                                activity, limited, until))
            transitions += waiting != (t.limited_since is not None)
            if a.kind == 'nudge_limit':
                nudges += 1
                activity = now + elapsed + 1
            if a.kind == 'recycle':
                ended = elapsed
        self.assertIsNotNone(ended)
        self.assertLessEqual(ended, CFG.limit_max_s + CFG.limit_margin_s + CFG.poll_s * 7)
        self.assertLessEqual(nudges, 1)
        self.assertLessEqual(transitions, 4)  # at most two start/end news pairs

    def test_repeated_limited_recycles_enter_breaker(self):
        t = tracker(had_limit=True)
        self.assertIsNone(rs.after_round(CFG, t, recycled=True, main_sha=''))
        self.assertEqual(t.recycles, 0)
        rs.after_round(CFG, t, recycled=True, main_sha='')
        self.assertEqual(t.recycles, 1)
        a = rs.after_round(CFG, t, recycled=True, main_sha='')
        self.assertEqual((a.kind, a.cause), ('diagnose', 'recycled'))

    def test_news_cancellation_names_cause_and_never_matches(self):
        for sentinel, activity, expected in (({'outcome': 'continue'}, T0, 'round completed'),
                                             (None, T0 + 1, 'planner active again'),
                                             (None, T0, 'reset reached')):
            with tempfile.TemporaryDirectory() as tmp:
                h = mock.Mock()
                s = rs.Supervisor(CFG, [], herdr=h)
                s.t = tracker(limited_since=T0, limit_until=T0 + 10, had_limit=True)
                o = obs(10, sentinel=sentinel, activity=activity)
                with mock.patch.object(rs, 'STATE', Path(tmp)), \
                     mock.patch.object(s, 'observe', return_value=o), \
                     mock.patch.object(s, 'end_session'), \
                     mock.patch.object(rs, 'main_sha', return_value=''), \
                     mock.patch.object(s, 'refresh_progress'), \
                     mock.patch.object(rs, 'news') as news, \
                     mock.patch.object(rs, 'log'), \
                     mock.patch.object(rs.time, 'time', return_value=T0 + 10), \
                     mock.patch.object(rs, 'after_round', side_effect=RuntimeError('end')):
                    try:
                        s.step()
                    except RuntimeError as exc:
                        self.assertEqual(str(exc), 'end')
                    message = news.call_args_list[0].args[1]
                    self.assertIn(expected, message)
                    self.assertFalse(limit_on_screen(message, T0)[0])

    @staticmethod
    def stamp(value):
        return rs.datetime.datetime.fromisoformat(value + '+00:00').timestamp()

    def test_fresh_screen_mentions_never_start_a_wait(self):
        screens = ["gh: API rate limited, retrying", "recursion limit reached",
                   "Usage limit on screen", "Usage limit: waiting until tomorrow",
                   rs.DIAGNOSE_PROMPT, "You've hit your weekly limit · resets Dec 4, 2pm (UTC)"]
        for screen in screens:
            with self.subTest(screen=screen), tempfile.TemporaryDirectory() as tmp:
                h = mock.Mock()
                h.agent.return_value = {'agent_status': 'working'}
                h.screen.return_value = screen
                sup = rs.Supervisor(CFG, [], herdr=h)
                sup.t = tracker()
                with mock.patch.object(rs, 'STATE', Path(tmp)), \
                     mock.patch.object(rs, 'newest_activity', return_value=T0 + 60):
                    o = sup.observe(T0 + 60)
                self.assertFalse(o.limited)
                rs.decide(CFG, sup.t, o)
                self.assertIsNone(sup.t.limited_since)
                self.assertFalse(sup.t.had_limit)

    def test_sentinel_ends_a_limit_wait(self):
        t = tracker()
        rs.decide(CFG, t, obs(0, activity=T0 - CFG.poll_s * 5, limited=True))
        action = rs.decide(CFG, t, obs(60, activity=T0, limited=True,
                                      sentinel={'outcome': 'continue'}))
        self.assertEqual(action.kind, 'next')
        self.assertIsNone(t.limited_since)
        self.assertFalse(t.had_limit)

    def test_activity_cancels_a_false_limit_wait(self):
        t = tracker()
        rs.decide(CFG, t, obs(0, activity=T0 - CFG.poll_s * 5, limited=True))
        action = rs.decide(CFG, t, obs(60, limited=True))
        self.assertNotEqual(action.reason, 'usage limit')
        self.assertIsNone(t.limited_since)
        self.assertFalse(t.had_limit)

    def test_elapsed_resets_do_not_roll_far_forward(self):
        for text, now in [
            ('resets Dec 4, 2pm (UTC)', '2026-12-04T14:00:10'),
            ('resets Feb 29, 2pm', '2026-12-04T14:00:10'),
            ('resets 3pm', '2026-12-04T15:00:10'),
        ]:
            with self.subTest(text=text):
                stamp = self.stamp(now)
                self.assertEqual(limit_on_screen('usage limit ' + text, stamp), (True, stamp))

    def test_old_limit_line_does_not_recycle_a_resumed_planner(self):
        t = tracker()
        rs.decide(CFG, t, obs(0, activity=T0 - CFG.poll_s * 5, limited=True))
        end = CFG.limit_max_s
        self.assertEqual(rs.decide(CFG, t, obs(end, activity=T0, limited=True)).kind,
                         'nudge_limit')
        for elapsed in range(60, int(CFG.settle_s) * 2, 60):
            action = rs.decide(CFG, t, obs(end + elapsed, limited=True))
            self.assertEqual(action.kind, 'wait')
            self.assertNotEqual(action.reason, 'usage limit')

    def test_reset_belongs_to_the_limit_line_and_allows_tui_suffixes(self):
        now = self.stamp('2026-12-04T12:00:00')
        for suffix in ('', ' │', ' · /upgrade'):
            screen = "elsewhere resets 1pm (UTC)\nordinary prose\nYou've hit your limit · resets 3pm (UTC)" + suffix
            self.assertEqual(limit_on_screen(screen, now),
                             (True, self.stamp('2026-12-04T15:00:00')))
        self.assertEqual(limit_on_screen("You've hit your limit\nresets 3pm (UTC)", now),
                         (True, self.stamp('2026-12-04T15:00:00')))
        self.assertEqual(limit_on_screen('usage limits are discussed here\nother prose\nresets 3pm', now),
                         (False, None))

    def test_adopted_wait_without_deadline_uses_bounded_fallback(self):
        t = tracker(limited_since=T0, had_limit=True)
        action = rs.decide(CFG, t, obs(60, activity=T0))
        self.assertEqual((action.kind, action.until), ('wait', T0 + CFG.limit_max_s))

    def test_limited_advancing_round_resets_breaker(self):
        t = tracker(had_limit=True, main_at_start='a', recycles=1,
                    no_advance=2, last_cause='recycled', repeats=1)
        self.assertIsNone(rs.after_round(CFG, t, recycled=False, main_sha='b'))
        self.assertEqual((t.recycles, t.no_advance, t.last_cause, t.repeats), (0, 0, '', 0))

    def test_detect_and_parse_screens(self):
        now = self.stamp('2026-12-03T12:00:00')
        cases = [
            ("You've hit your weekly limit · resets Dec 4, 2pm (UTC)", '2026-12-04T14:00:00'),
            ("You've hit your session limit · resets 3pm (UTC)", '2026-12-03T15:00:00'),
            ('5-hour limit reached ∙ resets 7pm', '2026-12-03T19:00:00'),
            ('usage limit reached', None), ('out of extra usage', None),
            ('out of usage resets tomorrow', None), ('rate-limited resets tomorrow', None),
            ('usage limit resets 2pm (UTC)', '2026-12-03T14:00:00'),
            ('usage limit resets 2:30pm', '2026-12-03T14:30:00'),
            ('usage limit resets Dec 4 at 2pm', '2026-12-04T14:00:00'),
            ('usage limit resets 2pm (PST)', None),
            ('usage limit resets 2pm PST', None),
            ('usage limit resets Feb 30, 2pm', None),
            ('usage limit resets 25pm', None),
            ('usage limit resets tomorrow', None),
        ]
        self.assertTrue(callable(rs.limit_notice) and callable(rs._parse_limit_reset))
        for screen, expected in cases:
            with self.subTest(screen=screen):
                self.assertEqual(limit_on_screen(screen, now),
                                 (True, self.stamp(expected) if expected else None))
        self.assertEqual(limit_on_screen('approval needed', now), (False, None))
        self.assertEqual(limit_on_screen('usage limit resets Jan 1, 2am (UTC)',
                         self.stamp('2026-12-31T12:00:00')),
                         (True, self.stamp('2027-01-01T02:00:00')))

    def test_observed_weekly_limit_replay_and_recovery(self):
        start = self.stamp('2026-12-02T22:00:00')
        reset = self.stamp('2026-12-04T14:00:00')
        for status in ('blocked', 'idle', 'done', 'working'):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                h = mock.Mock()
                h.agent.return_value = {'agent_status': status}
                h.screen.return_value = "You've hit your weekly limit · resets Dec 4, 2pm (UTC)"
                s = rs.Supervisor(CFG, [], herdr=h)
                s.t = rs.Tracker(round=5, started=start, last_progress=start,
                                 recycles=1, no_advance=2, last_cause='recycled', repeats=1)
                with mock.patch.object(rs, 'STATE', Path(tmp)), \
                     mock.patch.object(rs, 'newest_activity', return_value=start - CFG.poll_s * 5), \
                     mock.patch.object(s, 'refresh_progress'), \
                     mock.patch.object(rs, 'news') as news, \
                     mock.patch.object(rs, 'log'), \
                     mock.patch.object(rs.time, 'sleep'), \
                     mock.patch.object(rs.time, 'time') as clock:
                    for elapsed in range(0, 40 * 3600 + 1, 60):
                        clock.return_value = start + elapsed
                        self.assertTrue(s.step())
                        h.prompt.assert_not_called()
                        h.keys.assert_not_called()
                    h.prompt.assert_not_called()
                    h.keys.assert_not_called()
                    self.assertEqual(s.t.nudges, 0)
                    self.assertEqual(news.call_count, 1)
                    self.assertIn('Planner quota: waiting until', news.call_args.args[1])
                    clock.return_value = reset + 120
                    self.assertTrue(s.step())
                    h.prompt.assert_called_once()
                    self.assertEqual(s.t.nudges, 0)
                    self.assertEqual(news.call_count, 2)
                    clock.return_value += 60
                    self.assertTrue(s.step())
                    h.prompt.assert_called_once()
                    self.assertIsNone(rs.after_round(CFG, s.t, recycled=True, main_sha=''))
                    self.assertEqual((s.t.recycles, s.t.no_advance, s.t.repeats), (1, 2, 1))
                    clock.return_value = reset + 120 + CFG.settle_s
                    action = rs.decide(CFG, s.t, s.observe(clock.return_value))
                    self.assertEqual(action.kind, 'recycle')

    def test_unknown_reset_is_bounded_even_when_blocked(self):
        t = tracker()
        self.assertEqual(rs.decide(CFG, t, obs(0, activity=T0 - CFG.poll_s * 5, limited=True, status='blocked')).reason,
                         'usage limit')
        action = rs.decide(CFG, t, obs(CFG.limit_max_s, activity=T0, limited=True, status='blocked'))
        self.assertEqual(action.kind, 'nudge_limit')

    def test_missing_agent_waits_until_reset_then_recycles(self):
        t = tracker()
        self.assertEqual(rs.decide(CFG, t, obs(0, activity=T0 - CFG.poll_s * 5, limited=True)).kind, 'wait')
        self.assertEqual(rs.decide(CFG, t, obs(60, activity=T0, status=None)).kind, 'wait')
        self.assertEqual(rs.decide(CFG, t, obs(CFG.limit_max_s, activity=T0, status=None)).kind, 'recycle')

    def test_activity_after_free_nudge_returns_to_normal_dialog_rules(self):
        t = tracker(nudges=2)
        rs.decide(CFG, t, obs(0, activity=T0 - CFG.poll_s * 5, limited=True))
        end = CFG.limit_max_s
        self.assertEqual(rs.decide(CFG, t, obs(end, activity=T0, limited=True)).kind, 'nudge_limit')
        self.assertEqual(t.nudges, 2)
        self.assertEqual(rs.decide(CFG, t, obs(end + 1, status='blocked')).kind, 'wait')
        self.assertEqual(rs.decide(CFG, t, obs(end + 1 + CFG.blocked_s,
                                              status='blocked')).kind, 'deny')

    def test_adoption_preserves_pinned_deadline_even_without_agent(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rs, 'STATE', Path(tmp)):
            h = mock.Mock()
            h.agent.return_value = None
            rs._dump(Path(tmp) / 'current.json', {
                'round': 5, 'session': 's', 'tab': 't', 'started': T0,
                'usage_limit': {'limited_since': T0, 'limit_until': T0 + 100000,
                                'limit_resumed': None, 'had_limit': True, 'paused_s': 0.0,
                                'limit_nudged': True, 'limited_recycle': True}})
            s = rs.Supervisor(CFG, [], herdr=h)
            self.assertTrue(s.adopt())
            action = rs.decide(CFG, s.t, obs(50000, activity=T0, status=None))
            self.assertEqual((action.kind, action.until), ('wait', T0 + 100000))
            self.assertEqual(rs.decide(CFG, s.t, obs(100000, activity=T0, status=None)).kind, 'recycle')

    def test_margin_is_configurable(self):
        cfg = rs.with_overrides(CFG, ['limit_margin_s=300'])
        t = tracker()
        action = rs.decide(cfg, t, obs(0, activity=T0 - CFG.poll_s * 5, limited=True, limit_until=T0 + 100))
        self.assertEqual(action.until, T0 + 400)

    def test_wrapped_quote_is_checked_only_on_message_row(self):
        now = self.stamp('2026-12-04T12:00:00')
        screen = "You've hit your weekly limit\nresets 3pm (UTC) · see \"help\""
        self.assertIsNotNone(rs.limit_notice(screen))
        self.assertEqual(limit_on_screen(screen, now),
                         (True, self.stamp('2026-12-04T15:00:00')))
        h = mock.Mock()
        h.agent.return_value = {'agent_status': 'blocked'}
        h.screen.return_value = screen
        sup = rs.Supervisor(CFG, [], herdr=h)
        sup.t = tracker(started=now)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(rs, 'STATE', Path(tmp)), \
             mock.patch.object(rs, 'newest_activity', return_value=now - CFG.poll_s * 5):
            observed = sup.observe(now)
        self.assertTrue(observed.limited)
        self.assertEqual(observed.limit_until, self.stamp('2026-12-04T15:00:00'))
        self.assertIsNone(rs.limit_notice(screen.replace('weekly limit', 'weekly limit "quoted"')))

    def test_additional_client_forms_are_anchored_hard_limits(self):
        now = self.stamp('2026-12-04T12:00:00')
        for form in ('Usage limit reached again · set to continue automatically …',
                     'Goal paused · usage limit reached', 'spend limit reached'):
            for suffix in ('', ' · resets 3pm (UTC)'):
                with self.subTest(form=form, suffix=suffix):
                    screen = form + suffix
                    expected = self.stamp('2026-12-04T15:00:00') if suffix else None
                    self.assertEqual(limit_on_screen(screen, now), (True, expected))
                    t = tracker(started=now)
                    action = rs.decide(CFG, t, rs.Observation(
                        now=now, status='blocked', sentinel=None,
                        activity=now - CFG.poll_s * 5, limited=True, limit_until=expected))
                    self.assertEqual(action.until, expected + CFG.limit_margin_s if suffix
                                     else now + CFG.limit_max_s)
                    for prefix in ('The executor reports ', '12:', '+ ', '- '):
                        self.assertIsNone(rs.limit_notice(prefix + screen))

    def test_heavy_and_double_bordered_notices_and_resets(self):
        now = self.stamp('2026-12-04T12:00:00')
        for border in ('│', '┃', '║'):
            for suffix, expected in (('', None), (' · resets 3pm (UTC)',
                                     self.stamp('2026-12-04T15:00:00')),
                                    (f' {border}\n{border} resets Dec 4, {border}\n'
                                     f'{border} 3pm (UTC)', self.stamp('2026-12-04T15:00:00'))):
                with self.subTest(border=border, suffix=suffix):
                    screen = f"{border} You've hit your weekly limit{suffix} {border}"
                    self.assertEqual(limit_on_screen(screen, now), (True, expected))

    def test_codex_usage_limit_suffixes_are_not_planner_limits(self):
        for suffix in ('Upgrade to Pro to continue.', 'try again at 3pm (UTC).',
                       'try again in 2 hours.', 'Visit https://example.invalid/usage.'):
            for separator in ('. ', ' · ', '.\n'):
                with self.subTest(suffix=suffix, separator=separator):
                    screen = "You've hit your usage limit" + separator + suffix
                    self.assertEqual(limit_on_screen(screen, T0), (False, None))
        for screen in ("You've hit your weekly limit · resets 3pm (UTC)",
                       "You've hit your session limit", "You've hit your Opus limit",
                       "You've hit your usage limit · resets 3pm (UTC)",
                       "You've hit your usage limit /upgrade for more",
                       "You've hit your usage limit"):
            self.assertTrue(limit_on_screen(screen, T0)[0], screen)

    def test_codex_alternative_and_narrow_suffixes(self):
        for suffix in ('Upgrade to Plus to continue', 'To get more access now, upgrade',
                       'Upgrade to Pro to continue', 'Try again in 2 hours',
                       'Visit https://example.invalid/usage'):
            for wrapped in (suffix, suffix.replace(' ', '\n')):
                for border in ('', '│', '┃', '║', '|'):
                    rows = ("You've hit your usage limit.\n" + wrapped).splitlines()
                    screen = '\n'.join(f'{border} {row} {border}' for row in rows)
                    with self.subTest(screen=screen):
                        self.assertEqual(limit_on_screen(screen, T0), (False, None))
            self.assertEqual(limit_on_screen("You've hit your usage limit. " + suffix, T0),
                             (False, None))

    def test_complete_bare_notice_does_not_consume_unrelated_row(self):
        for suffix in ('Visit the project page', 'Try again in the test runner',
                       'Upgrade to Pro for the separate executor'):
            for border in ('', '│', '┃', '║', '|'):
                screen = f"{border} You've hit your usage limit {border}\n{border} {suffix} {border}"
                self.assertEqual(limit_on_screen(screen, T0), (True, None), screen)

    def test_codex_moved_separator_excludes_every_listed_suffix(self):
        for suffix in ('Upgrade to Pro', 'Upgrade to Plus', 'To get more access now',
                       'Try again at 3pm', 'Try again in 2 hours', 'Visit the usage page'):
            for separator in ('\n. ', '\n.\n', ' ·\n', ' ∙\n', ' •\n'):
                for border in ('', '│', '┃', '║', '|'):
                    rows = ("You've hit your usage limit" + separator + suffix).splitlines()
                    screen = '\n'.join(f'{border} {row} {border}' for row in rows)
                    with self.subTest(screen=screen):
                        self.assertIsNone(rs.limit_notice(screen))

    def test_bare_notice_ambiguity_covers_every_listed_suffix(self):
        for suffix in ('Upgrade to Pro', 'Upgrade to Plus', 'To get more access now',
                       'Try again at 3pm', 'Try again in 2 hours', 'Visit the usage page'):
            screen = "You've hit your usage limit\n" + suffix
            self.assertEqual(limit_on_screen(screen, T0), (True, None), screen)

    def test_word_splits_and_repeated_gutters_remain_known_limits(self):
        for suffix in ('Upgra\nde to Pro', 'To get more ac\ncess now', 'Try ag\nain in 2 hours'):
            screen = "You've hit your usage limit.\n" + suffix
            self.assertEqual(limit_on_screen(screen, T0), (True, None), screen)
        for glyph in ('⎿', '●', '⚠'):
            screen = f"{glyph} You've hit your usage limit.\n{glyph} Upgrade to Pro"
            self.assertEqual(limit_on_screen(screen, T0), (True, None), screen)

    def test_repeated_middle_dot_gutters_already_exclude_codex(self):
        for glyph in ('•', '·', '∙'):
            screen = f"{glyph} You've hit your usage limit.\n{glyph} Upgrade to Pro"
            self.assertEqual(limit_on_screen(screen, T0), (False, None), screen)

    def test_unlisted_suffix_depends_on_row_form(self):
        for separator, expected in (('. ', False), ('.\n', True), (' · ', True), ('\n', True)):
            screen = "You've hit your usage limit" + separator + "Try again later"
            self.assertEqual(limit_on_screen(screen, T0), (expected, None), screen)

    def test_wrapped_separator_boundaries_remain_known_limits(self):
        for suffix in ('Upgrade to Pro', 'Upgrade to Plus', 'To get more access now',
                       'Try again at 3pm', 'Try again in 2 hours', 'Visit the usage page'):
            for separator, expected in (('\n· ', True), ('\n·\n', True),
                                        ('\n.', True), ('\n. ', False), ('\n.\n', False)):
                for border in ('', '│', '┃', '║', '|'):
                    rows = ("You've hit your usage limit" + separator + suffix).splitlines()
                    screen = '\n'.join(f'{border} {row} {border}' for row in rows)
                    with self.subTest(screen=screen):
                        self.assertEqual(limit_on_screen(screen, T0), (expected, None))

    def test_separator_gutters_need_a_same_row_period(self):
        for glyph in ('•', '·', '∙'):
            for separator, expected in (('.\n', False), ('\n', True), ('\n. ', False),
                                        (f'\n{glyph} . ', True)):
                screen = (f"{glyph} You've hit your usage limit" + separator
                          + f'{glyph} Upgrade to Pro')
                self.assertEqual(limit_on_screen(screen, T0), (expected, None), screen)

    def test_eight_day_reset_includes_margin_and_can_remind_just_before_end(self):
        now = self.stamp('2026-12-04T12:00:00')
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(rs, 'STATE', Path(tmp)), \
             mock.patch.object(rs, 'newest_activity', return_value=now - 600), \
             mock.patch.object(rs.Supervisor, 'refresh_progress'), \
             mock.patch.object(rs, 'news') as news, \
             mock.patch.object(rs, 'log'), \
             mock.patch.object(rs.time, 'time', return_value=now) as clock:
            sup = self.supervised(tmp, 'spend limit reached · resets Dec 12, 12pm (UTC)', now)
            deadline = now + 8 * 86400 + CFG.limit_margin_s
            for day in range(9):
                clock.return_value = now + day * 86400
                self.assertTrue(sup.step())
                self.assertEqual(news.call_count, day + 1)
                self.assertIn('waiting until', news.call_args.args[1])
                self.assertEqual(sup.t.limit_until, deadline)
            self.assertEqual(deadline - clock.return_value, 120)
            sup.herdr.prompt.assert_not_called()
            sup.herdr.keys.assert_not_called()
            sup.herdr.close_tab.assert_not_called()
            clock.return_value = deadline
            self.assertTrue(sup.step())
            self.assertEqual(news.call_count, 10)
            self.assertIn('wait ended; reset reached', news.call_args.args[1])
            sup.herdr.prompt.assert_called_once()
            clock.return_value += CFG.poll_s
            self.assertTrue(sup.step())
            self.assertEqual(news.call_count, 10)

    def test_changed_screen_date_does_not_move_active_wait_deadline(self):
        now = self.stamp('2026-12-04T12:00:00')
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(rs, 'STATE', Path(tmp)), \
             mock.patch.object(rs, 'newest_activity', return_value=now - 600):
            sup = self.supervised(tmp, 'spend limit reached · resets Dec 13, 12pm (UTC)', now)
            deadline = now + 9 * 86400 + CFG.limit_margin_s
            action = rs.decide(CFG, sup.t, sup.observe(now))
            self.assertEqual((action.kind, action.until), ('wait', deadline))
            for day in (12, 14):
                sup.herdr.screen.return_value = f'spend limit reached · resets Dec {day}, 12pm (UTC)'
                observed = sup.observe(now + 600)
                self.assertEqual(observed.limit_until, now + (day - 4) * 86400)
                action = rs.decide(CFG, sup.t, observed)
                self.assertEqual((action.kind, action.until), ('wait', deadline))

    def test_long_wait_news_repeats_daily_and_survives_adoption(self):
        now = self.stamp('2026-12-04T12:00:00')
        for days, date in ((9, 'Dec 13'), (32, 'Jan 5')):
            with self.subTest(days=days), tempfile.TemporaryDirectory() as tmp, \
                 mock.patch.object(rs, 'STATE', Path(tmp)), \
                 mock.patch.object(rs, 'newest_activity', return_value=now - 600), \
                 mock.patch.object(rs.Supervisor, 'refresh_progress'), \
                 mock.patch.object(rs, 'news') as news, \
                 mock.patch.object(rs, 'log'), \
                 mock.patch.object(rs.time, 'time', return_value=now) as clock:
                sup = self.supervised(tmp, f'spend limit reached · resets {date}, 12pm (UTC)', now)
                deadline = now + days * 86400 + CFG.limit_margin_s
                for elapsed, count in ((0, 1), (86399, 1), (86400, 2), (86401, 2),
                                       (172799, 2), (172800, 3)):
                    clock.return_value = now + elapsed
                    self.assertTrue(sup.step())
                    self.assertEqual(news.call_count, count)
                    self.assertEqual(sup.t.limit_until, deadline)
                    if elapsed == 86400:
                        sup = rs.Supervisor(CFG, [], herdr=sup.herdr)
                        self.assertTrue(sup.adopt())
                for call in news.call_args_list:
                    self.assertIn('waiting until', call.args[1])
                    self.assertFalse(limit_on_screen(call.args[1], now)[0])
                sup.herdr.keys.assert_not_called()
                sup.herdr.prompt.assert_not_called()
                sup.herdr.close_tab.assert_not_called()
                self.assertEqual((sup.t.nudges, sup.t.recycles), (0, 0))

    def test_monthly_reset_waits_beyond_eight_days(self):
        now = self.stamp('2026-12-04T12:00:00')
        reset = self.stamp('2027-01-01T14:00:00')
        screen = 'spend limit reached · resets Jan 1, 2pm (UTC)'
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(rs, 'STATE', Path(tmp)), \
             mock.patch.object(rs, 'newest_activity', return_value=now - 600):
            sup = self.supervised(tmp, screen, now)
            for elapsed in (0, 120, 720, 40 * 3600, reset - now - 1):
                observed = sup.observe(now + elapsed)
                self.assertEqual(observed.limit_until, reset)
                action = rs.decide(CFG, sup.t, observed)
                self.assertEqual((action.kind, action.until), ('wait', reset + CFG.limit_margin_s))

    def test_monthly_date_horizon_keeps_stale_dates_bounded(self):
        now = self.stamp('2026-12-04T12:00:00')
        for date, expected in (
            ('Dec 13, 12pm', '2026-12-13T12:00:00'),
            ('Jan 4, 12pm', '2027-01-04T12:00:00'),
            ('Jan 5, 12pm', '2027-01-05T12:00:00'),  # exactly 32 days
            ('Jan 5, 12:01pm', '2026-12-04T12:00:00'),
            ('Jun 1, 12pm', '2026-12-04T12:00:00'),
            ('Dec 3, 12pm', '2026-12-04T12:00:00'),
            ('Dec 4, 12pm', '2026-12-04T12:00:00'),
        ):
            with self.subTest(date=date):
                self.assertEqual(limit_on_screen('spend limit reached · resets ' + date, now),
                                 (True, self.stamp(expected)))

    def test_no_test_only_screen_parser_in_production(self):
        self.assertFalse(hasattr(rs, 'limit_on_screen'))

    def test_notice_docs_have_no_notice_rows(self):
        text = (ROOT / '.agent/supervisor.md').read_text(encoding='utf-8')
        for line in text.splitlines():
            self.assertIsNone(rs.limit_notice(line), line)

    def test_sources_in_heavy_and_double_borders_are_not_notices(self):
        for name in ('.agent/supervisor.md', 'scripts/round_supervisor.py'):
            text = (ROOT / name).read_text(encoding='utf-8')
            for n, line in enumerate(text.splitlines(), 1):
                for border in ('┃', '║'):
                    for shown in (line, f'{n:6}\t{line}', f'{n}:{line}',
                                  f'{name}:{n}:{line}', f'+{line}', f'-{line}'):
                        self.assertIsNone(rs.limit_notice(f'{border} {shown} {border}'), shown)

    def test_own_sources_on_screen_are_not_notices(self):
        # LP-02 item 1: the planner reads, greps and diffs these files all the time.
        for name in ('.agent/supervisor.md', 'scripts/round_supervisor.py',
                     'tests/test_round_supervisor.py'):
            text = (ROOT / name).read_text(encoding='utf-8')
            matched = []
            for n, line in enumerate(text.splitlines(), 1):
                for shown in (line, f'{n:6}\t{line}', f'{n}:{line}', f'{name}:{n}:{line}',
                              f'{n} {line}', f'+{line}', f'-{line}', f'+ {line}', f'- {line}',
                              f'│ {line} │', f'| {line} |', f'  ⎿  {line}', f'● {line}',
                              f'│ {n:4} + {line} │'):
                    if limit_on_screen(shown, T0)[0]:
                        matched.append(shown)
            self.assertEqual(matched, [], name)
            self.assertEqual(limit_on_screen(text, T0), (False, None), name)

    def test_notice_is_recognised_by_its_form(self):
        now = self.stamp('2026-12-04T12:00:00')
        reset = self.stamp('2026-12-04T19:00:00')
        for notice in ("You've hit your weekly limit · resets 7pm (UTC)",
                       "You’ve hit your limit · resets 7pm",
                       "You've hit your org's monthly usage limit · resets 7pm",
                       "You're out of extra usage · resets 7pm",
                       "Weekly limit reached ∙ resets 7pm",
                       "Opus 5 limit reached ∙ resets 7pm",
                       "5-hour limit reached ∙ resets 7pm"):
            for shown in (notice, f'  ⎿  {notice}', f'│ {notice} │', f'| {notice} |',
                          f'● {notice}', f'⚠ {notice}', f'{notice} · /upgrade'):
                self.assertEqual(limit_on_screen(shown, now), (True, reset), shown)
            for shown in (f'"{notice}"', f"'{notice}',", f'{notice}"', f'`{notice}`',
                          f'85:{notice}', f'    85\t{notice}', f'+{notice}', f'- {notice}',
                          f'The screen showed {notice}'):
                self.assertFalse(limit_on_screen(shown, now)[0], shown)
        for shown in ("You've hit your limit", "Claude usage limit reached.",
                      "Claude usage limit reached. Your limit will reset at 7pm (UTC).",
                      "You're out of extra usage"):
            self.assertEqual(limit_on_screen(shown, now), (True, None), shown)
        self.assertFalse(limit_on_screen('usage limit reached and the planner waits', now)[0])

    def test_approaching_warning_is_not_a_hard_limit(self):
        # LP-02 item 2
        now = self.stamp('2026-12-04T12:00:00')
        hard = "You've hit your session limit · resets 3pm (UTC)"
        for warning in ('Approaching usage limit · resets 7pm',
                        'Approaching weekly limit · resets Dec 5, 2pm (UTC)',
                        "You've used 90% of your weekly limit · resets Dec 4, 2pm (UTC)",
                        "You're close to your usage limit · resets 7pm",
                        '90% of usage limit reached · resets 7pm'):
            for shown in (warning, f'│ {warning} │', f'  ⎿  {warning}'):
                self.assertEqual(limit_on_screen(shown, now), (False, None), shown)
                for screen in (f'{hard}\n{shown}', f'{shown}\n{hard}'):
                    self.assertEqual(limit_on_screen(screen, now),
                                     (True, self.stamp('2026-12-04T15:00:00')), screen)

    def test_time_only_reset_up_to_18_hours_ahead_is_waited_for(self):
        # LP-02 item 3; the same rule holds when midnight lies between notice and reset.
        for text, seen, expected in (
            ('3pm', '2026-12-04T21:00:00', '2026-12-05T15:00:00'),  # 18 h ahead
            ('3pm', '2026-12-04T20:59:00', None),                   # passed 5 h 59 min ago
            ('3pm', '2026-12-05T02:00:00', '2026-12-05T15:00:00'),
            ('11pm', '2026-12-05T01:00:00', None),                  # passed 2 h ago, yesterday
            ('11pm', '2026-12-05T05:00:00', '2026-12-05T23:00:00'),  # 18 h ahead, same day
            ('11:55pm', '2026-12-05T00:05:00', '2026-12-05T00:05:00'),  # the 15-minute rule
        ):
            with self.subTest(text=text, seen=seen):
                self.assertEqual(
                    limit_on_screen(f"You've hit your limit · resets {text}", self.stamp(seen)),
                    (True, self.stamp(expected) if expected else None))

    def supervised(self, tmp, screen, started, status='blocked'):
        h = mock.Mock()
        h.agent.return_value = {'agent_status': status}
        h.screen.return_value = screen
        sup = rs.Supervisor(CFG, [], herdr=h)
        sup.t = tracker(started=started, last_progress=started)
        rs._dump(Path(tmp) / 'current.json',
                 {'round': 4, 'session': 's', 'tab': 't', 'started': started})
        return sup

    def test_wait_end_news_tells_bound_from_reset_across_restart(self):
        # LP-02 item 4
        now = self.stamp('2026-12-04T12:00:00')
        for screen, wait, expected in (
            ("You've hit your limit", CFG.limit_max_s, 'wait bound expired'),
            ("You've hit your limit · resets 6pm", CFG.limit_max_s + CFG.limit_margin_s,
             'reset reached'),
        ):
            for restart in (False, True):
                with self.subTest(screen=screen, restart=restart), \
                     tempfile.TemporaryDirectory() as tmp, \
                     mock.patch.object(rs, 'STATE', Path(tmp)), \
                     mock.patch.object(rs, 'newest_activity', return_value=now - 600), \
                     mock.patch.object(rs.Supervisor, 'refresh_progress'), \
                     mock.patch.object(rs, 'news') as news, \
                     mock.patch.object(rs, 'log'), \
                     mock.patch.object(rs.time, 'time', return_value=now) as clock:
                    sup = self.supervised(tmp, screen, now)
                    sup.step()
                    if restart:
                        herdr, sup = sup.herdr, rs.Supervisor(CFG, [], herdr=sup.herdr)
                        herdr.agent.return_value = {'agent_status': 'blocked'}
                        self.assertTrue(sup.adopt())
                    clock.return_value = now + wait
                    sup.step()
                    message = news.call_args_list[-1].args[1]
                    self.assertEqual(news.call_count, 2)
                    self.assertIn(expected, message)
                    self.assertEqual('reset reached' in message, expected == 'reset reached')
                    self.assertFalse(limit_on_screen(message, now)[0])

    def test_unknown_reset_with_hourly_writes_cannot_outlast_the_cap(self):
        # LP-02 item 5: each write cancels the wait, and five polls later a new one starts.
        now = self.stamp('2026-12-04T12:00:00')
        bound = CFG.round_cap_s + CFG.limit_max_s + CFG.settle_s + CFG.poll_s
        for screen in ("You've hit your limit", "You've hit your limit · resets tomorrow"):
            for status in ('blocked', 'idle'):
                for every in (60, 350):
                    for restart in (False, True):
                        with self.subTest(screen=screen, status=status, every=every,
                                          restart=restart), \
                             tempfile.TemporaryDirectory() as tmp, \
                             mock.patch.object(rs, 'STATE', Path(tmp)), \
                             mock.patch.object(rs, 'newest_activity') as activity, \
                             mock.patch.object(rs.Supervisor, 'refresh_progress'), \
                             mock.patch.object(rs.Supervisor, 'end_session',
                                               side_effect=RuntimeError('recycled')), \
                             mock.patch.object(rs, 'news'), mock.patch.object(rs, 'log'), \
                             mock.patch.object(rs.time, 'time') as clock:
                            sup = self.supervised(tmp, screen, now, status)
                            ended = None
                            for elapsed in range(0, 2 * 86400, CFG.poll_s):
                                clock.return_value = now + elapsed
                                activity.return_value = now + elapsed - elapsed % (every * 60)
                                if restart and elapsed % 7200 == 3000:
                                    sup = rs.Supervisor(CFG, [], herdr=sup.herdr)
                                    self.assertTrue(sup.adopt())
                                sup.t.last_progress = now + elapsed  # only the cap may end it
                                try:
                                    sup.step()
                                except RuntimeError as exc:
                                    self.assertEqual(str(exc), 'recycled')
                                    ended = elapsed
                                    break
                            self.assertIsNotNone(ended)
                            self.assertLessEqual(ended, bound)

    def test_current_json_without_the_new_fields_still_loads(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rs, 'STATE', Path(tmp)):
            sup = self.supervised(tmp, '', T0)
            cur = rs._load(Path(tmp) / 'current.json')
            cur['usage_limit'] = {'limited_since': T0, 'limit_until': T0 + 100, 'had_limit': True}
            rs._dump(Path(tmp) / 'current.json', cur)
            with mock.patch.object(rs, 'log'):
                self.assertTrue(sup.adopt())
            self.assertEqual((sup.t.limit_bound_only, sup.t.bound_paused_s), (False, 0.0))


class AgyRunnerTests(unittest.TestCase):
    def test_config_from_supports_agy_and_defaults_strong_model(self):
        cfg = rs.config_from({"supervisor": {"runner": "agy"}})
        self.assertEqual(cfg.runner, "agy")
        self.assertEqual(cfg.strong_model, "")
        custom = rs.config_from({"supervisor": {"runner": "agy", "strong_model": "gemini-4-neon-xhigh"}})
        self.assertEqual(custom.strong_model, "gemini-4-neon-xhigh")
        over = rs.config_from({"supervisor": {"runner": "agy", "strong_model": "gemini-4-neon-high"}}, runner_override="claude")
        self.assertEqual((over.runner, over.strong_model), ("claude", ""))
        same_over = rs.config_from({"supervisor": {"runner": "agy", "strong_model": "gemini-4-neon-xhigh"}}, runner_override="agy")
        self.assertEqual((same_over.runner, same_over.strong_model), ("agy", "gemini-4-neon-xhigh"))
        rs._WARNED.clear()
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            bad = rs.config_from({"supervisor": {"runner": "bogus"}})
        self.assertEqual(bad.runner, "claude")
        self.assertIn("runner must be one of", buf.getvalue())

    def test_permission_args_for_agy(self):
        self.assertEqual(
            rs.permission_args({}, "agy"),
            ("--mode", "auto", "--dangerously-skip-permissions"),
        )
        self.assertEqual(
            rs.permission_args({"supervisor": {"permission_mode": "accept-edits"}}, "agy"),
            ("--mode", "accept-edits"),
        )
        self.assertEqual(rs.permission_args({}, "claude"), ("--permission-mode", "auto"))

    def test_herdr_start_for_agy_uses_kind_agy_without_claude_flags(self):
        calls = []

        def fake_run(cmd, _t):
            calls.append(cmd)
            return 0, json.dumps({"result": {}})

        herdr = rs.Herdr(fake_run, runner="agy")
        herdr.start("p1", "ignored-uuid", 3, ["--mode", "auto", "--dangerously-skip-permissions"])
        self.assertEqual(len(calls), 1)
        cmd = calls[0]
        self.assertIn("--kind", cmd)
        self.assertEqual(cmd[cmd.index("--kind") + 1], "agy")
        self.assertNotIn("--session-id", cmd)
        self.assertNotIn("-n", cmd)
        self.assertEqual(cmd[-3:], ["--mode", "auto", "--dangerously-skip-permissions"])

    def test_newest_activity_for_agy_reads_brain_logs(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rs, "AGY_BRAIN", Path(tmp)):
            self.assertEqual(rs.newest_activity("missing", T0, runner="agy"), T0)
            logs = Path(tmp) / "conv-123" / ".system_generated" / "logs"
            logs.mkdir(parents=True)
            tr = logs / "transcript.jsonl"
            tr.write_text("{}\n")
            os.utime(tr, (T0 + 500, T0 + 500))
            self.assertEqual(rs.newest_activity("conv-123", T0, runner="agy"), T0 + 500)
            # Subagent transcript newer than parent counts as activity too.
            subs = Path(tmp) / "conv-123" / ".system_generated" / "subagents"
            subs.mkdir(parents=True)
            (subs / "sub-999.json").write_text("{}")
            sub_logs = Path(tmp) / "sub-999" / ".system_generated" / "logs"
            sub_logs.mkdir(parents=True)
            sub_tr = sub_logs / "transcript.jsonl"
            sub_tr.write_text("{}\n")
            os.utime(sub_tr, (T0 + 800, T0 + 800))
            self.assertEqual(rs.newest_activity("conv-123", T0, runner="agy"), T0 + 800)

    def test_adopt_skips_other_runner_and_keeps_round_monotonic(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rs, "STATE", Path(tmp)):
            rs._dump(
                Path(tmp) / "current.json",
                {
                    "round": 24,
                    "session": "claude-uuid",
                    "tab": "w1E:t1QD",
                    "started": T0,
                    "usage_limit": {"had_limit": True, "limited_since": T0, "limit_until": T0 + 99999},
                },
            )
            sup = rs.Supervisor(rs.Config(runner="agy"), [], herdr=FakeHerdr([]))
            with mock.patch.object(rs, "log"):
                self.assertFalse(sup.adopt())
            self.assertEqual(sup.t.round, 24)
            self.assertIsNone(sup.t.limited_since)
            # If the old runner's agent is still live, switching runners refuses rather than colliding.
            live_old = [{"name": rs.AGENT, "agent": "claude", "cwd": str(rs.ROOT), "agent_status": "idle"}]
            sup2 = rs.Supervisor(rs.Config(runner="agy"), [], herdr=FakeHerdr(live_old))
            with self.assertRaises(SystemExit):
                sup2.adopt()
            # If the agent belongs to another repo, cwd guard fires first.
            other_repo = [{"name": rs.AGENT, "agent": "claude", "cwd": "/other/repo", "agent_status": "idle"}]
            sup3 = rs.Supervisor(rs.Config(runner="agy"), [], herdr=FakeHerdr(other_repo))
            with self.assertRaises(SystemExit) as ctx:
                sup3.adopt()
            self.assertIn("/other/repo", str(ctx.exception))

    def test_begin_round_on_agy_handles_null_agent_session_and_observe_persists_it(self):
        prompts = []

        class AgyHerdr(FakeHerdr):
            def __init__(self):
                super().__init__([
                    {
                        "name": rs.AGENT,
                        "agent": "agy",
                        "agent_status": "idle",
                        "cwd": str(rs.ROOT),
                        "agent_session": None,
                    }
                ])
                self.started = []

            def new_tab(self):
                return "t9", "p9"

            def start(self, pane, session, round_no, extra):
                self.started.append((pane, session, round_no, extra))

            def prompt(self, text):
                prompts.append(text)
                return 0, ""

            def screen(self):
                return ""

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(rs, "STATE", Path(tmp)),
            mock.patch.object(rs, "main_sha", return_value="deadbeef"),
            mock.patch.object(rs.time, "time", return_value=T0 + 200),
            mock.patch.object(rs.time, "sleep"),
            mock.patch.object(rs, "news"),
            mock.patch.object(rs, "log"),
        ):
            herdr = AgyHerdr()
            sup = rs.Supervisor(rs.Config(runner="agy", strong_model="gemini-4-neon-high"), [], herdr=herdr)
            sup.begin_round(25)
            self.assertEqual(len(prompts), 1)
            self.assertIn("RUNNER OVERRIDE (D-108)", prompts[0])
            self.assertIn("run agy --role increment -- -p --mode auto --dangerously-skip-permissions", prompts[0])
            # Once agent_session populates later, observe() captures and persists it.
            herdr.listed[0]["agent_session"] = {"agent": "agy", "value": "conv-abc-123"}
            sup.observe(T0 + 260)
            self.assertEqual(sup.session, "conv-abc-123")
            cur = rs._load(Path(tmp) / "current.json")
            self.assertEqual(cur["runner"], "agy")
            self.assertEqual(cur["session"], "conv-abc-123")

    def test_preflight_blocks_any_working_runner_in_root(self):
        claude_busy = [{"agent": "claude", "cwd": str(rs.ROOT), "name": "other", "pane_id": "p2", "agent_status": "working"}]
        agy_busy = [{"agent": "agy", "cwd": str(rs.ROOT), "name": "other", "pane_id": "p2", "agent_status": "working"}]
        claude_idle = [{"agent": "claude", "cwd": str(rs.ROOT), "name": "other", "pane_id": "p2", "agent_status": "idle"}]
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(rs, "STATE", Path(tmp)),
            mock.patch.dict(os.environ, {"HERDR_ENV": "1", "HERDR_WORKSPACE_ID": "w1", "HERDR_PANE_ID": "p1"}),
        ):
            # Idle sessions do not block.
            rs.Supervisor(rs.Config(runner="agy"), [], herdr=FakeHerdr(claude_idle)).preflight(allow_other=False)
            # Any working session (claude or agy) in ROOT blocks unless allow_other=True.
            with self.assertRaises(SystemExit):
                rs.Supervisor(rs.Config(runner="agy"), [], herdr=FakeHerdr(claude_busy)).preflight(allow_other=False)
            with self.assertRaises(SystemExit):
                rs.Supervisor(rs.Config(runner="agy"), [], herdr=FakeHerdr(agy_busy)).preflight(allow_other=False)


class AgyLimitTests(unittest.TestCase):
    """agy (Antigravity CLI) words and times its quota notices differently from Claude Code."""

    AGY = rs.dataclasses.replace(CFG, runner='agy')
    stamp = staticmethod(UsageLimitTests.stamp)
    # The quota screen of a live agy planner on 2026-12-18, without its account rows.
    SCREEN = "\n".join((
        "    supervisor then runs a diagnosing round first. Then end your turn; a new session takes",
        "    the next round.",
        "",
        "⚠ You've reached your Google AI Ultra quota limit. Resets Dec 24 at 3:59 PM.",
        "Add AI credits:",
        "",
        "─" * 100,
        ">",
        "─" * 100,
        "Antigravity CLI  quota limit reached",
        "Quota limit reached  (Google AI Ultra)",
        "",
        "> Add AI credits",
        "  Purchase top-up credits in your browser",
        "  Switch model",
        "  Continue with another available model (/model)",
        "  Not now",
        "  Wait until quota resets Dec 24 at 3:59 PM",
        "",
        "Keyboard: ↑/↓ Navigate  enter Select  esc Close",
        "",
        " " * 60 + "accept-edits · Claude Sonnet 5.5 · medium",
    ))
    # The HTTP 429 texts in the agy CLI log of 2026-12-17 and 18, with the time span each names.
    MESSAGES = (
        ("Third-party quota reached. Please switch to Gemini models or upgrade your subscription "
         "to increase your limits. Resets in 162h32m13s", 162 * 3600 + 32 * 60 + 13),
        ("5-hour third-party usage limit reached. Switch to Gemini models or wait for your limit "
         "to reset. Resets in 4h33m37s", 4 * 3600 + 33 * 60 + 37),
        ("Individual quota reached. Please upgrade your subscription to increase your limits. "
         "Resets in 100h2m50s", 100 * 3600 + 2 * 60 + 50),
    )

    def setUp(self):
        # agy states local time: read it in a zone that is not UTC (POSIX form, needs no tzdata).
        zone = mock.patch.dict(os.environ, {'TZ': 'EET-2'})
        zone.start()
        rs.time.tzset()
        self.addCleanup(rs.time.tzset)
        self.addCleanup(zone.stop)

    def supervised(self, screen, started, status='blocked'):
        h = mock.Mock()
        h.agent.return_value = {'agent_status': status}
        h.screen.return_value = screen
        h.prompt.return_value = (0, '')
        sup = rs.Supervisor(self.AGY, [], herdr=h)
        sup.t = tracker(started=started, last_progress=started)
        return sup

    def test_the_live_quota_screen_reads_as_limited_until_its_local_reset(self):
        now = self.stamp('2026-12-18T14:00:00')
        reset = self.stamp('2026-12-24T13:59:00')  # 15:59 where the planner runs, UTC+2 here
        self.assertEqual(limit_on_screen(self.SCREEN, now), (True, reset))
        message, chooser = (self.SCREEN.splitlines()[n] for n in (3, 17))
        for shown in (message, message.removeprefix('⚠ '), f'│ {message} │', chooser,
                      message.replace(' Resets', '\nResets'), message.replace(' at ', ' at\n')):
            self.assertEqual(limit_on_screen(shown, now), (True, reset), shown)
        # a zone, should agy name one, is kept; Claude Code's times stay UTC
        self.assertEqual(limit_on_screen(message.replace('PM.', 'PM (UTC).'), now),
                         (True, self.stamp('2026-12-24T15:59:00')))
        self.assertEqual(limit_on_screen("You've hit your limit · resets 3pm", now),
                         (True, self.stamp('2026-12-18T15:00:00')))

    def test_the_429_messages_read_as_limited_for_the_time_span_they_name(self):
        now = self.stamp('2026-12-17T17:04:00')
        for text, span in self.MESSAGES:
            for shown in (text, f'⚠ {text}.', f'● {text}', f'│ {text} │',
                          rs.textwrap.fill(f'⚠ {text}', 100), rs.textwrap.fill(f'⚠ {text}', 60),
                          rs.textwrap.fill(f'⚠ {text}', 60) + '\nAdd AI credits:\nhttps://x.test'):
                self.assertEqual(limit_on_screen(shown, now), (True, now + span), shown)
            bare = text.split(' Resets')[0]
            self.assertEqual(limit_on_screen(f'⚠ {bare}\nAdd AI credits:', now), (True, None))
            self.assertEqual(limit_on_screen(f'⚠ {bare} Resets in 900h', now), (True, None))

    def test_text_about_limits_is_not_an_agy_notice(self):
        prompts = rs.AGY_RUNNER_PROMPT + rs.DIAGNOSE_PROMPT + rs.ROUND_PROMPT
        log_row = ("E1218 02:11:31.141830    5711 errorreport.go:271] agent executor error: "
                   "transport error (ResourceExhausted, HTTP 429): " + self.MESSAGES[2][0])
        copies = [form.format(text) for text, _ in self.MESSAGES
                  for form in ('"{}"', '85:{}', '    85\t{}', '+{}', '- {}', 'The screen showed {}')]
        for shown in (prompts, 'Approaching usage limit · resets at 3pm', 'time limit reached',
                      log_row, 'Antigravity CLI  quota limit reached',
                      'Quota limit reached  (Google AI Ultra)', 'Disk quota reached on /data',
                      'Individual quota reached and the planner waits', *copies):
            self.assertEqual(limit_on_screen(shown, T0), (False, None), shown[:90])

    def test_a_time_span_is_read_once_because_it_ages_on_screen(self):
        now = self.stamp('2026-12-17T17:04:00')
        text, span = self.MESSAGES[0]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rs, 'STATE', Path(tmp)), \
             mock.patch.object(rs, 'newest_activity', return_value=now - 600):
            sup = self.supervised(f'⚠ {text}', now)
            for later in (0, 3600, 100 * 3600):
                self.assertEqual(sup.observe(now + later).limit_until, now + span)

    def test_the_reset_is_waited_out_then_the_chooser_closed_and_the_planner_asked_on(self):
        start = self.stamp('2026-12-17T17:04:00')
        text, span = self.MESSAGES[0]  # 162 h: far beyond limit_max_s and the round cap
        end = start + span + CFG.limit_margin_s
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rs, 'STATE', Path(tmp)), \
             mock.patch.object(rs, 'newest_activity', return_value=start - 600) as activity, \
             mock.patch.object(rs.Supervisor, 'refresh_progress'), \
             mock.patch.object(rs, 'news'), mock.patch.object(rs, 'log') as log, \
             mock.patch.object(rs.time, 'sleep'), mock.patch.object(rs.time, 'time') as clock:
            sup = self.supervised(f'⚠ {text}', start)
            sent = lambda: [c[0] for c in sup.herdr.method_calls if c[0] in ('keys', 'prompt')]
            for stamp in range(int(start), int(end), 600):
                clock.return_value = stamp
                self.assertTrue(sup.step())
            self.assertEqual((sent(), sup.t.nudges, sup.t.limit_until), ([], 0, end))
            self.assertEqual([c.args[0] for c in log.call_args_list], ['round 4: wait usage limit'])
            clock.return_value = end
            self.assertTrue(sup.step())
            self.assertEqual(sent(), ['keys', 'prompt'])  # Herdr refuses a prompt while it is open
            sup.herdr.keys.assert_called_once_with('esc')
            self.assertEqual((sup.t.nudges, sup.t.paused_s), (0, end - start))
            # the planner works again: the wait counts neither as silence nor toward the round cap
            activity.return_value = clock.return_value = end + 60
            sup.herdr.agent.return_value = {'agent_status': 'working'}
            self.assertTrue(sup.step())
            self.assertEqual((sent(), log.call_args.args[0]), (['keys', 'prompt'], 'round 4: wait '))

    def test_a_time_span_left_on_screen_is_not_waited_for_twice(self):
        # The same notice, still shown after its reset: one nudge, one bounded wait, then recycle.
        now = self.stamp('2026-12-17T17:04:00')
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rs, 'STATE', Path(tmp)), \
             mock.patch.object(rs, 'newest_activity', return_value=now - 600) as activity, \
             mock.patch.object(rs.Supervisor, 'refresh_progress'), \
             mock.patch.object(rs.Supervisor, 'end_session', side_effect=RuntimeError('recycled')), \
             mock.patch.object(rs, 'news'), mock.patch.object(rs, 'log'), \
             mock.patch.object(rs.time, 'sleep'), mock.patch.object(rs.time, 'time') as clock:
            sup = self.supervised('⚠ Individual quota reached. Resets in 1h0m0s', now)
            ended = None
            for elapsed in range(0, 5 * 86400, CFG.poll_s):
                clock.return_value = now + elapsed
                try:
                    sup.step()
                except RuntimeError as exc:
                    self.assertEqual(str(exc), 'recycled')
                    ended = elapsed
                    break
                if sup.herdr.prompt.call_count == 1 and activity.return_value < now:
                    activity.return_value = now + elapsed + 1  # the nudge writes the transcript
            self.assertIsNotNone(ended)
            self.assertLessEqual(ended, 3600 + CFG.limit_margin_s + CFG.limit_max_s + CFG.poll_s * 7)
            sup.herdr.prompt.assert_called_once()
            sup.herdr.keys.assert_called_once_with('esc')

    def limited_rounds(self, limit_until, wait_s):
        """Rounds that meet a limit at once, are asked on at its end and never answer."""
        t, routes = tracker(main_at_start='a'), []
        for _ in range(8):
            t = tracker(main_at_start='a', recycles=t.recycles, no_advance=t.no_advance,
                        limited_recycle=t.limited_recycle, diagnosing=t.diagnosing,
                        last_cause=t.last_cause, repeats=t.repeats)
            seen = {'activity': T0 - 600, 'limited': True, 'limit_until': limit_until}
            asked = rs.decide(CFG, t, obs(0, **seen))
            if wait_s:
                self.assertEqual(asked.reason, 'usage limit')
                asked = rs.decide(CFG, t, obs(wait_s, **seen))
            self.assertEqual(asked.kind, 'nudge_limit')
            ended = rs.decide(CFG, t, obs(wait_s + CFG.settle_s, **seen))
            self.assertEqual(ended.kind, 'recycle')
            breaker = rs.after_round(CFG, t, recycled=True, main_sha='a')
            routes.append(rs.between_rounds(CFG, t, ended, breaker, now=T0).kind)
            if routes[-1] == 'halt':
                break
        return routes, t

    def test_rounds_that_waited_for_a_stated_reset_never_add_up_to_a_halt(self):
        # 2026-12-17 and 18: four limited rounds in a row were recycled and the loop halted.
        routes, t = self.limited_rounds(T0 + 3600, 3600 + CFG.limit_margin_s)
        self.assertEqual((routes, t.recycles, t.no_advance), (['next'] * 8, 0, 0))

    def test_a_notice_without_a_future_reset_still_reaches_the_breaker(self):
        # The bound that is kept: only the first such recycle is exempt, the rest count.
        for limit_until, wait_s in ((None, CFG.limit_max_s), (T0 - 3600, 0)):
            routes, _ = self.limited_rounds(limit_until, wait_s)
            self.assertEqual(routes, ['next', 'next', 'diagnose', 'diagnose', 'halt'])

    def test_a_nudge_herdr_could_not_deliver_spends_no_nudge(self):
        # Rounds 254 and 255: one of the three logged nudges reached the agy CLI.
        now = T0 + CFG.silence_s + 60
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rs, 'STATE', Path(tmp)), \
             mock.patch.object(rs, 'newest_activity', return_value=T0), \
             mock.patch.object(rs.Supervisor, 'refresh_progress'), \
             mock.patch.object(rs, 'news') as news, mock.patch.object(rs, 'log') as log, \
             mock.patch.object(rs.time, 'time', return_value=now) as clock:
            sup = self.supervised('an ordinary screen', T0, status='idle')
            sup.herdr.prompt.return_value = (1, 'agent_blocked')
            self.assertTrue(sup.step())
            self.assertEqual((sup.t.nudges, sup.t.undelivered, sup.t.last_nudge), (0, 1, now))
            self.assertIn('did not reach', news.call_args.args[1])
            self.assertIn('agent_blocked', log.call_args.args[0])
            sup.herdr.prompt.return_value = (0, '')
            clock.return_value = now + CFG.nudge_gap_s
            self.assertTrue(sup.step())
            self.assertEqual((sup.t.nudges, sup.t.undelivered), (1, 0))
            self.assertIn('Nudged the planner', news.call_args.args[1])

    def test_three_undelivered_nudges_in_a_row_recycle_under_their_own_reason(self):
        late = obs(CFG.silence_s, activity=T0)
        self.assertEqual(rs.decide(CFG, tracker(undelivered=CFG.max_nudges - 1), late).kind,
                         'nudge_silent')
        ended = rs.decide(CFG, tracker(undelivered=CFG.max_nudges), late)
        self.assertEqual((ended.kind, ended.reason),
                         ('recycle', '3 nudges in a row could not be delivered'))


class RoleModelTests(unittest.TestCase):
    CONFIG = {
        "supervisor": {
            "models": {
                "claude": {
                    "planner": "claude-opus-5-5",
                    "increment": ["claude-opus-5-5", "claude-sonnet-5-5"],
                    "consult": "claude-fable-5-2",
                },
                "agy": {"planner": "claude-opus-5-5-high", "consult": "gemini-4-carbon-high"},
            }
        }
    }

    def pinned(self, extra=(), **cfg):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rs, "STATE", Path(tmp)):
            with mock.patch.object(rs, "CONFIG", self.CONFIG):
                sup = rs.Supervisor(rs.Config(**cfg), extra, FakeHerdr([]))
                sup.pin_model()
        return sup

    def test_the_committed_table_is_valid_and_lists_the_configured_models(self):
        cfg, _ = rs.pinned_models(rs.config_from(rs.CONFIG), ())
        self.assertEqual(cfg.default_model, "gemini-4-neon-medium")
        self.assertEqual(cfg.strong_model, rs.config_from(rs.CONFIG).strong_model)

    def test_planner_flags_keep_subagents_off_the_consult_model(self):
        sup = self.pinned(default_model="claude-opus-5-5")
        self.assertIn("Agent(model:fable)", sup.extra[sup.extra.index("--settings") + 1])
        self.assertEqual(sup.cfg.strong_model, "claude-fable-5-2")  # D-128's one stuck round

    def test_an_unlisted_planner_model_is_refused_and_a_named_one_not_passed_twice(self):
        for kw in ({"default_model": "claude-fable-5-2"}, {"extra": ("--model=fable",)}):
            with self.subTest(kw=kw), self.assertRaises(SystemExit):
                self.pinned(**kw)
        self.assertNotIn("--model=opus", self.pinned(("--model=opus",)).extra)

    def test_an_unlisted_strong_model_falls_back_to_the_planners(self):
        sup = self.pinned(runner="agy", strong_model="gemini-4-neon-high")
        self.assertEqual(sup.cfg.strong_model, "claude-opus-5-5-high")

    def test_an_unset_strong_model_comes_from_the_table(self):
        self.assertEqual(self.pinned(default_model="claude-opus-5-5").cfg.strong_model, "claude-fable-5-2")
        without = {"supervisor": {"models": {"claude": {"planner": "claude-opus-5-5"}}}}
        with mock.patch.object(self, "CONFIG", without):
            self.assertEqual(self.pinned().cfg.strong_model, "claude-opus-5-5")

    def test_the_tracked_settings_keep_every_session_off_the_consult_model(self):
        # LP-23 (3): red when .claude/settings.json loses its model or one of the two denials
        settings = json.loads((ROOT / ".claude/settings.json").read_text())
        table = rs.loop_models.load_table(ROOT)
        self.assertEqual(settings.get("model"), table["claude"]["planner"][0])
        for denied in ("Agent(model:fable)", "Agent(model:claude-fable*)"):
            self.assertIn(denied, settings["permissions"]["deny"])

    def test_the_audit_accepts_the_strong_model_only_in_a_stuck_round(self):
        sup, posted = self.pinned(strong_model="claude-fable-5-2"), []
        found = [("claude-fable-5-2", "planner", 7)]
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(rs, "STATE", Path(tmp)),
            mock.patch.object(rs, "CONFIG", self.CONFIG),
            mock.patch.object(rs, "news", lambda *a, **_k: posted.append(a)),
            mock.patch.object(rs.loop_models, "audit", lambda *_a, **_k: list(found)),
            mock.patch.object(rs.loop_models, "lane_paths", lambda _r: []),
        ):
            sup.t.diagnosing = sup.t.stuck = True
            sup.audit_models(100.0)
            self.assertEqual(posted, [])
            found.append(("claude-fable-5-2", "lane-a1", 2))  # a lane never may
            sup.audit_models(200.0)
            self.assertEqual(len(posted), 1)
            sup.t.diagnosing = sup.t.stuck = False
            sup.audit_models(300.0)
        self.assertEqual(len(posted), 2)

    def test_the_round_audit_posts_one_issue_and_covers_the_time_between_rounds(self):
        sup = self.pinned()
        since, posted = [], []

        def fake(_table, start, **_kw):
            since.append(start)
            return [("claude-fable-5-2", "planner", 7)] if len(since) == 1 else []

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(rs, "STATE", Path(tmp)),
            mock.patch.object(rs, "CONFIG", self.CONFIG),
            mock.patch.object(rs, "news", lambda *a, **_k: posted.append(a)),
            mock.patch.object(rs.loop_models, "audit", fake),
            mock.patch.object(rs.loop_models, "lane_paths", lambda _r: []),
        ):
            sup.t.started = 5.0
            sup.audit_models(100.0)
            sup.audit_models(200.0)
        self.assertEqual(since, [5.0, 100.0])
        self.assertEqual([p[0] for p in posted], ["issue"])


class StartRefusalTests(unittest.TestCase):
    """LP-23 (1) and (4): the real script on a temporary root, with fakes for herdr, git and gh."""

    TABLE = '[supervisor.models.claude]\nplanner = "claude-opus-5-5"\n'

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / ".agent-runs" / "supervisor"
        (self.root / "bin").mkdir()
        for name in ("herdr", "git", "gh"):
            fake = self.root / "bin" / name
            fake.write_text(f'#!/bin/sh\necho "{name} $*" >> "{self.root}/calls"\nexit 1\n')
            fake.chmod(0o755)

    def script(self, *args):
        env = {"PATH": str(self.root / "bin"), "HOME": str(self.root), "HERDR_ENV": "1",
               "HERDR_WORKSPACE_ID": "w1", "ROUND_SUPERVISOR_ROOT": str(self.root)}
        return subprocess.run([sys.executable, str(ROOT / "scripts/round_supervisor.py"), *args],
                              env=env, cwd=self.root, capture_output=True, text=True, timeout=60)

    def write(self, config):
        path = self.root / ".agent" / "config.toml"
        path.parent.mkdir(exist_ok=True)
        path.unlink(missing_ok=True)
        if config is not None:
            path.write_bytes(config.encode("latin-1"))

    def news(self):
        path = self.state / "news.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_a_start_without_a_readable_table_is_refused(self):
        for config, reason in (
            (None, "is missing"),
            ("[supervisor\n", "cannot be read"),
            ("\xff\xfe", "cannot be read"),
            ('[supervisor]\nrunner = "claude"\n', "no [supervisor.models] table"),
            ("[supervisor.models]\n", "no [supervisor.models] table"),
            ('[supervisor]\nmodels = "x"\n', "models must be a table, got 'x'"),
            ('supervisor = "x"\n', "[supervisor] must be a table, got 'x'"),
            ('[supervisor.models.codex]\nplanner = "g"\n', "no planner model"),
        ):
            for args in (("run",), ("up", "--for", "8h"), ("run", "--dry-run")):
                with self.subTest(config=config, args=args):
                    shutil.rmtree(self.state, ignore_errors=True)
                    (self.root / "calls").unlink(missing_ok=True)
                    self.write(config)
                    done = self.script(*args)
                    self.assertEqual(done.returncode, 1)
                    last = done.stderr.splitlines()[-1]
                    self.assertTrue(last.startswith("refusing: "), done.stderr)
                    self.assertIn(reason, last)
                    self.assertIn(".agent/config.toml", last)
                    self.assertNotIn("Traceback", done.stderr)
                    self.assertFalse((self.root / "calls").exists())  # nothing was started
                    self.assertFalse((self.state / "deadline.json").exists())
                    if "--dry-run" in args:
                        self.assertFalse(self.state.exists())  # it changes nothing
                        continue
                    self.script(*args)  # tried again: the news says it once
                    (item,) = self.news()
                    self.assertEqual(item["kind"], "issue")
                    self.assertTrue(item["text"].startswith("The loop did not start: "), item["text"])
                    self.assertIn(reason, item["text"])
                    self.assertLessEqual(len(item["text"]), rs.NOTE_MAX)

    def test_a_model_outside_the_table_is_in_the_news_too(self):
        self.write(self.TABLE)
        done = self.script("run", "--claude-arg=--model=fable")
        self.assertIn("refusing: fable is not a planner model", done.stderr)
        self.assertIn("fable is not a planner model", self.news()[0]["text"])

    def test_a_dry_run_refuses_the_model_arguments_that_run_refuses(self):
        # LP-24 (3): the dry run did not look at --claude-arg
        self.write(self.TABLE)
        for args in (["--claude-arg=--model=fable"], ["--claude-arg=--model", "--claude-arg=fable"],
                     ["--claude-arg=-m", "--claude-arg=fable"], ["--agent-arg=--model=claude-fable-5-2"]):
            with self.subTest(args=args):
                shutil.rmtree(self.state, ignore_errors=True)
                dry = self.script("run", "--dry-run", *args)
                self.assertFalse(self.state.exists())
                real = self.script("run", *args)
                self.assertIn("is not a planner model", real.stderr)
                self.assertEqual((dry.returncode, dry.stderr), (real.returncode, real.stderr))
                self.assertFalse((self.root / "calls").exists())
        done = self.script("run", "--dry-run", "--claude-arg=--model=opus")
        self.assertNotIn("refusing", done.stderr)

    def test_a_refusal_stands_when_its_note_cannot_be_written_or_the_news_read(self):
        # LP-24 (4): red when the guard around the note in settle_models is removed
        self.write(self.TABLE)
        runs = self.root / ".agent-runs"
        runs.write_text("not a directory")
        unwritable = self.script("run", "--claude-arg=--model=fable")
        runs.unlink()
        self.state.mkdir(parents=True)
        (self.state / "news.jsonl").write_bytes(b"\xff\n")
        unreadable = self.script("run", "--claude-arg=--model=fable")
        for case, done in (("unwritable", unwritable), ("unreadable", unreadable)):
            with self.subTest(case=case):
                self.assertEqual(done.returncode, 1)
                self.assertTrue(done.stderr.startswith("refusing: fable is not a planner model"), done.stderr)
                self.assertNotIn("Traceback", done.stderr)

    def test_a_readable_table_lets_the_start_go_on(self):
        self.write(self.TABLE)
        for args in (("run",), ("up",), ("run", "--dry-run")):  # on to the fake herdr, which fails
            with self.subTest(args=args):
                (self.root / "calls").unlink(missing_ok=True)
                self.assertNotIn("refusing", self.script(*args).stderr)
                self.assertIn("herdr", (self.root / "calls").read_text())

    def test_a_round_in_progress_can_still_report_with_a_broken_config(self):
        for config in (None, "[supervisor\n", 'supervisor = "x"\n', '[supervisor]\nmodels = "x"\n'):
            with self.subTest(config=config):
                self.write(config)
                self.assertEqual(self.script("note", "--kind", "result", "--text", "ok").returncode, 0)
                done = self.script("complete", "--outcome", "continue")
                self.assertIn("no supervised round is open", done.stderr)


# An agent CLI with something that starts a session; what follows it up to the end of the command.
_AGENT_START = re.compile(
    r"(?<![\w./-])(?:(?:claude|agy)(?= +(?:-[\w-]|\"))|codex(?= +(?:-[\w-]|\"|exec\b|e\b|review\b|resume\b))"
    r"|opencode(?= +(?:-[\w-]|run\b))|herdr agent start\b)[^`;]*")


def unnamed_launches(text):
    """Launch examples in prose, code spans or code blocks that neither name a model nor go through
    ``loop_models.py run``, which pins one."""
    text = re.sub(r"<[^<>\n]+>", "X", re.sub(r"\s+", " ", text))
    found = []
    for match in _AGENT_START.finditer(text):
        if re.search(r"loop_models\.py run $", text[: match.start()]):
            continue
        line = re.split(r"[.,:)] |\.$", match[0])[0]
        if line.startswith("herdr"):
            found += [] if re.search(r" (?:--model|-m)[ =]", line) else [line]
        else:
            found += rs.loop_models.script_problems(line, {})
    return found


class LaunchExampleTests(unittest.TestCase):
    """LP-22: whoever copies a launch from the instructions starts it on a named model."""

    def test_no_launch_example_starts_an_agent_on_an_unnamed_model(self):
        files = [p for p in sorted((ROOT / ".agent").rglob("*")) if p.suffix in (".md", ".toml")]
        self.assertIn(ROOT / ".agent/commands/plan-round.md", files)
        texts = {str(p.relative_to(ROOT)): p.read_text() for p in files}
        texts |= {name: getattr(rs, name) for name in dir(rs) if name.endswith(("_PROMPT", "_NUDGE"))}
        texts |= {f"rendered {kind}": rs.round_prompt(rs.ROUND_PROMPT, 1, cfg)
                  for kind, cfg in (("claude", STRONG), ("agy", rs.Config(runner="agy")))}
        self.assertIn("ROUND_PROMPT", texts)
        self.assertIn("AGY_RUNNER_PROMPT", texts)
        for name, text in texts.items():
            with self.subTest(source=name):
                self.assertEqual(unnamed_launches(text), [])

    def test_the_search_sees_an_unnamed_launch_and_accepts_a_named_one(self):
        for text in (
            'Start it with `claude -p <flags> -- "<task>"`.',
            'run claude -p\n  <flags> -- "<the lane\'s full task>"; never block',
            'codex exec --approve-for-me -C <worktree> "<task>"',
            "```sh\nagy -p --mode auto task\n```",
            "opencode run <task>",
            "`claude -p <task>`, and name the model with --model",
            "herdr agent start lane --kind claude --pane p -- -p <task>",
        ):
            with self.subTest(text=text):
                self.assertEqual(len(unnamed_launches(text)), 1)
        for text in (
            'python3 scripts/loop_models.py run claude --role increment -- -p <flags> -- "<task>"',
            'python3 scripts/loop_models.py run\n  codex --role increment -- exec "<task>"',
            'claude -p <flags> --model <default_model> -- "<task>"',
            'codex exec -m <model> "<task>"',
            "Executor lanes run on Claude Code; codex is an alternative.",
            "  claude - increment: claude-opus-5-5; watch: claude-haiku-5-5",
            "herdr agent start lane --kind claude --pane p -- --model <model>",
        ):
            with self.subTest(text=text):
                self.assertEqual(unnamed_launches(text), [])

    def test_the_round_prompt_says_whose_model_an_unnamed_launch_takes(self):
        text = " ".join(rs.round_prompt(rs.ROUND_PROMPT, 1, STRONG).split())  # LP-22 (3)
        self.assertIn("an unnamed lane inherits the user's default, an unnamed Agent call its parent's", text)

    def test_the_diagnosing_prompt_promises_a_strong_round_only_while_there_is_one(self):
        text = " ".join(rs.DIAGNOSE_PROMPT.split())  # LP-22 (7)
        self.assertIn("one strong-model round (D-128) unless already used since main last moved", text)


if __name__ == "__main__":
    unittest.main()
