"""Tests for LY-07 visibility policy (analysis/visibility.py)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from analysis.signals import Signal
from analysis.visibility import (
    HIDE_PROVISIONAL_MIN,
    SHOW_PROVISIONAL_MAX,
    VisibilityPolicy,
    filter_visible,
    is_visible,
    load_visibility_policy,
)

PASSED_G04_TABLE = """\
# G-04 — Is the fast layer close enough to the slow layer?

## Hypothesis
Fast-layer provisional signals agree closely enough with slow-layer confirmed signals.

## Threshold
Disagreement <= 0.10: show_provisional; 0.10 < disagreement <= 0.30: cautious; > 0.30: hide_provisional.

## Method
Synthetic test fixture.

## Numbers
| Signal | Disagreement |
| --- | --- |
| move | 0.08 |
| sequence_fit | 0.10 |
| register_fit | 0.22 |
| support | 0.30 |
| redundancy | 0.35 |
| topic | 0.00 |

## Verdict
passed — operator

## Fallback taken
none
"""

PASSED_G04_PERCENT_AND_MALFORMED = """\
# G-04 — Is the fast layer close enough to the slow layer?

## Numbers
- move: 9.5%
- sequence_fit: 25%
- register_fit: 31%
- support: NaN
- redundancy: -0.05
- topic: 1.5

## Verdict
passed — operator
"""

FAILED_G04 = """\
# G-04 — Is the fast layer close enough to the slow layer?

## Numbers
| Signal | Disagreement |
| --- | --- |
| move | 0.02 |

## Verdict
failed — operator
"""

INCONCLUSIVE_G04 = """\
# G-04 — Is the fast layer close enough to the slow layer?

## Numbers
- move: 0.05

## Verdict
inconclusive — operator
"""


def _sig(kind: str = "move", layer: str = "provisional", node_id: str = "s1") -> Signal:
    return Signal(
        node_id=node_id,
        level="sentence",
        kind=kind,
        value="claim",
        confidence=0.8,
        method_ref="test/v1",
        layer=layer,
        computed_at="2026-12-15T00:00:00Z",
    )


class ThresholdConstantsTest(unittest.TestCase):
    def test_architecture_section_6_thresholds(self):
        self.assertEqual(SHOW_PROVISIONAL_MAX, 0.10)
        self.assertEqual(HIDE_PROVISIONAL_MIN, 0.30)


class UnpassedOrMissingGateTest(unittest.TestCase):
    def test_missing_g04_hides_all_provisional_and_shows_confirmed(self):
        with tempfile.TemporaryDirectory() as d:
            policy = load_visibility_policy(Path(d))
            self.assertFalse(policy.gate_passed)
            self.assertEqual(policy.mode_for("move"), "hide_provisional")
            self.assertEqual(policy.mode_for("redundancy"), "hide_provisional")
            self.assertFalse(is_visible(_sig("move", "provisional"), policy))
            self.assertFalse(is_visible(_sig("move", "provisional"), policy, show_cautious=True))
            self.assertTrue(is_visible(_sig("move", "confirmed"), policy))

    def test_failed_g04_hides_provisional_even_with_low_rates(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-04.md").write_text(FAILED_G04, encoding="utf-8")
            policy = load_visibility_policy(p)
            self.assertFalse(policy.gate_passed)
            self.assertEqual(policy.mode_for("move"), "hide_provisional")
            self.assertFalse(is_visible(_sig("move", "provisional"), policy))
            self.assertTrue(is_visible(_sig("move", "confirmed"), policy))

    def test_inconclusive_g04_hides_provisional(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-04.md").write_text(INCONCLUSIVE_G04, encoding="utf-8")
            policy = load_visibility_policy(p)
            self.assertFalse(policy.gate_passed)
            self.assertEqual(policy.mode_for("move"), "hide_provisional")

    def test_default_repo_results_dir_loads_passed_g04_policy(self):
        policy = load_visibility_policy()
        self.assertTrue(policy.gate_passed)
        self.assertEqual(policy.mode_for("move"), "cautious")
        self.assertEqual(policy.mode_for("redundancy"), "show_provisional")
        self.assertFalse(is_visible(_sig("move", "provisional"), policy))
        self.assertTrue(is_visible(_sig("move", "provisional"), policy, show_cautious=True))
        self.assertTrue(is_visible(_sig("redundancy", "provisional"), policy))
        self.assertTrue(is_visible(_sig("move", "confirmed"), policy))


class PassedGateParsingTest(unittest.TestCase):
    def test_markdown_table_thresholds_and_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-04.md").write_text(PASSED_G04_TABLE, encoding="utf-8")
            policy = load_visibility_policy(p)
            self.assertTrue(policy.gate_passed)
            # <= 0.10 including 0.00 and boundary 0.10 -> show_provisional
            self.assertEqual(policy.mode_for("topic"), "show_provisional")
            self.assertEqual(policy.mode_for("move"), "show_provisional")
            self.assertEqual(policy.mode_for("sequence_fit"), "show_provisional")
            # 0.10 < r <= 0.30 including boundary 0.30 -> cautious
            self.assertEqual(policy.mode_for("register_fit"), "cautious")
            self.assertEqual(policy.mode_for("support"), "cautious")
            # > 0.30 -> hide_provisional
            self.assertEqual(policy.mode_for("redundancy"), "hide_provisional")
            # unknown / unlisted kind -> hide_provisional
            self.assertEqual(policy.mode_for("unknown_kind"), "hide_provisional")

    def test_percentages_and_malformed_rates_fail_safe(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-04.md").write_text(PASSED_G04_PERCENT_AND_MALFORMED, encoding="utf-8")
            policy = load_visibility_policy(p)
            self.assertTrue(policy.gate_passed)
            self.assertEqual(policy.mode_for("move"), "show_provisional")
            self.assertEqual(policy.mode_for("sequence_fit"), "cautious")
            self.assertEqual(policy.mode_for("register_fit"), "hide_provisional")
            # NaN, negative, > 1 all fail safe to hide_provisional
            self.assertEqual(policy.mode_for("support"), "hide_provisional")
            self.assertEqual(policy.mode_for("redundancy"), "hide_provisional")
            self.assertEqual(policy.mode_for("topic"), "hide_provisional")


class StructuredPolicyAndFilteringTest(unittest.TestCase):
    def test_from_rates_handles_edge_and_malformed_values(self):
        policy = VisibilityPolicy.from_rates(
            {
                "move": 0.10,
                "sequence_fit": 0.30,
                "register_fit": 0.3001,
                "support": float("nan"),
                "redundancy": float("inf"),
                "topic": -0.1,
            },
            gate_passed=True,
        )
        self.assertEqual(policy.mode_for("move"), "show_provisional")
        self.assertEqual(policy.mode_for("sequence_fit"), "cautious")
        self.assertEqual(policy.mode_for("register_fit"), "hide_provisional")
        self.assertEqual(policy.mode_for("support"), "hide_provisional")
        self.assertEqual(policy.mode_for("redundancy"), "hide_provisional")
        self.assertEqual(policy.mode_for("topic"), "hide_provisional")

    def test_from_rates_bool_and_over_one_fail_safe(self):
        policy = VisibilityPolicy.from_rates(
            {"move": False, "sequence_fit": True, "register_fit": 1.01, "support": "bad"},
            gate_passed=True,
        )
        for kind in ("move", "sequence_fit", "register_fit", "support"):
            self.assertEqual(policy.mode_for(kind), "hide_provisional")

    def test_from_rates_when_gate_not_passed_hides_everything(self):
        policy = VisibilityPolicy.from_rates({"move": 0.01}, gate_passed=False)
        self.assertEqual(policy.mode_for("move"), "hide_provisional")
        self.assertFalse(is_visible(_sig("move", "provisional"), policy))
        self.assertTrue(is_visible(_sig("move", "confirmed"), policy))

    def test_cautious_hidden_by_default_and_shown_with_opt_in(self):
        policy = VisibilityPolicy.from_rates(
            {"move": 0.05, "sequence_fit": 0.20, "redundancy": 0.40},
            gate_passed=True,
        )
        s_show = _sig("move", "provisional", "n1")
        s_cautious = _sig("sequence_fit", "provisional", "n2")
        s_hide = _sig("redundancy", "provisional", "n3")
        s_confirmed = _sig("redundancy", "confirmed", "n4")

        default_visible = filter_visible([s_show, s_cautious, s_hide, s_confirmed], policy)
        self.assertEqual(default_visible, (s_show, s_confirmed))

        cautious_visible = filter_visible(
            [s_show, s_cautious, s_hide, s_confirmed], policy, show_cautious=True
        )
        self.assertEqual(cautious_visible, (s_show, s_cautious, s_confirmed))

    def test_is_visible_rejects_non_signal(self):
        policy = VisibilityPolicy.from_rates({"move": 0.05}, gate_passed=True)
        with self.assertRaises(TypeError):
            is_visible("not-a-signal", policy)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
