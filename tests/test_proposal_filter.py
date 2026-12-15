"""Offline unit tests for VF-08 verification-panel proposal filter (R313/A367).

All tests run offline with zero network calls and zero skips, using temporary
directories for G-08 verdict fixtures, real VerificationPanel/AxisEntry/build_panel
instances, and real generation.propose.Proposal instances.
"""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import unittest
from pathlib import Path

from generation.propose import Proposal
from generation.run_record import GenerationRunRecord, SamplingParams
from service.proposal_filter import (
    G08_GATE,
    HIDDEN_REASON_MEANING,
    MEANING_AXIS,
    FilteredCandidate,
    FilteredProposal,
    filter_candidates,
    filter_proposal,
    meaning_axis_fails,
)
from service.verify_panel import (
    ARCHITECTURE_ANCHOR,
    METHODS_DOC,
    AxisEntry,
    VerificationPanel,
    build_panel,
)


def _panel_with_overrides(
    original: str,
    candidate: str,
    overrides: dict[str, AxisEntry] | None = None,
) -> VerificationPanel:
    """Build a real VerificationPanel and replace named axis entries."""
    base = build_panel(original, candidate)
    if not overrides:
        return base
    axes = tuple(overrides.get(entry.axis, entry) for entry in base.axes)
    return VerificationPanel(axes=axes, methods=base.methods)


def _ok_axis(axis: str, value: dict[str, object]) -> AxisEntry:
    return AxisEntry(
        axis=axis,
        status="ok",
        value=value,
        confidence="test-fixture",
        method_link=ARCHITECTURE_ANCHOR,
        implementation=None,
        note="synthetic test fixture",
    )


def _write_g08(directory: Path, verdict_line: str) -> Path:
    path = directory / f"{G08_GATE}.md"
    path.write_text(
        f"# Gate {G08_GATE}\n\n## Verdict\n\n{verdict_line}\n",
        encoding="utf-8",
    )
    return path


class MeaningAxisFailsTest(unittest.TestCase):
    def test_absent_meaning_axis_returns_false(self):
        panel = VerificationPanel(axes=(), methods=(METHODS_DOC,))
        self.assertFalse(meaning_axis_fails(panel, 0.8))

    def test_not_available_meaning_axis_returns_false(self):
        panel = build_panel("The rig weighs 5 kg.", "The rig weighs 5 kg.")
        self.assertEqual(panel.entry(MEANING_AXIS).status, "not_available")
        self.assertFalse(meaning_axis_fails(panel, 0.8))

    def test_entailment_below_equal_and_above_threshold(self):
        below = _panel_with_overrides(
            "a", "b", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.79})}
        )
        at_bound = _panel_with_overrides(
            "a", "b", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.8})}
        )
        above = _panel_with_overrides(
            "a", "b", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.95})}
        )
        self.assertTrue(meaning_axis_fails(below, 0.8))
        self.assertFalse(meaning_axis_fails(at_bound, 0.8))
        self.assertFalse(meaning_axis_fails(above, 0.8))

    def test_preserved_bool_fallback_when_entailment_absent(self):
        failing = _panel_with_overrides(
            "a", "b", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"preserved": False})}
        )
        passing = _panel_with_overrides(
            "a", "b", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"preserved": True})}
        )
        self.assertTrue(meaning_axis_fails(failing, 0.8))
        self.assertFalse(meaning_axis_fails(passing, 0.8))

    def test_non_finite_or_malformed_entailment_never_hides(self):
        bad_values = [
            {"entailment": math.nan},
            {"entailment": math.inf},
            {"entailment": -math.inf},
            {"entailment": True},
            {"entailment": False},
            {"entailment": "0.1"},
            {"entailment": None},
            {"entailment": math.nan, "preserved": False},
            {"preserved": "no"},
            {},
        ]
        for value in bad_values:
            with self.subTest(value=value):
                panel = _panel_with_overrides(
                    "a", "b", {MEANING_AXIS: _ok_axis(MEANING_AXIS, value)}
                )
                self.assertFalse(meaning_axis_fails(panel, 0.8))

    def test_non_dict_value_returns_false(self):
        entry = AxisEntry(
            axis=MEANING_AXIS,
            status="ok",
            value="bad",  # type: ignore[arg-type]
            confidence="test-fixture",
            method_link=ARCHITECTURE_ANCHOR,
            implementation=None,
            note="malformed value",
        )
        panel = _panel_with_overrides("a", "b", {MEANING_AXIS: entry})
        self.assertFalse(meaning_axis_fails(panel, 0.8))


class GateG08FallbackTest(unittest.TestCase):
    def test_default_results_dir_filters_nothing(self):
        failing_panel = _panel_with_overrides(
            "The rig weighs 5 kg.",
            "The rig weighs 5 kg.",
            {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.1})},
        )
        result = filter_candidates(["cand-0"], [failing_panel], threshold=0.8)
        self.assertIsInstance(result, FilteredProposal)
        self.assertFalse(result.gate_active)
        self.assertEqual(result.hidden_count, 0)
        self.assertEqual(result.hidden, ())
        self.assertEqual(len(result.visible), 1)
        self.assertEqual(result.total_count, 1)
        self.assertFalse(result.visible[0].hidden)
        self.assertIsNone(result.visible[0].reason)

    def test_non_passing_g08_verdicts_filter_nothing(self):
        failing_panel = _panel_with_overrides(
            "a", "b", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.1})}
        )
        for verdict in ("failed", "provisional", "blocked", "pending"):
            with self.subTest(verdict=verdict):
                with tempfile.TemporaryDirectory() as tmp:
                    _write_g08(Path(tmp), verdict)
                    result = filter_candidates(
                        ["cand-0"], [failing_panel], threshold=0.8, results_dir=Path(tmp)
                    )
                    self.assertFalse(result.gate_active)
                    self.assertEqual(result.hidden_count, 0)
                    self.assertEqual(len(result.visible), 1)


class PassingGateFilterTest(unittest.TestCase):
    def test_hides_only_failing_meaning_and_preserves_order_and_viewability(self):
        p0_pass = _panel_with_overrides(
            "orig", "c0", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.92})}
        )
        p1_fail_ent = _panel_with_overrides(
            "orig", "c1", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.45})}
        )
        p2_bound = _panel_with_overrides(
            "orig", "c2", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.8})}
        )
        p3_fail_bool = _panel_with_overrides(
            "orig", "c3", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"preserved": False})}
        )
        p4_unavail = build_panel("orig", "c4")

        with tempfile.TemporaryDirectory() as tmp:
            _write_g08(Path(tmp), "passed — agreement met threshold")
            result = filter_candidates(
                ["c0", "c1", "c2", "c3", "c4"],
                [p0_pass, p1_fail_ent, p2_bound, p3_fail_bool, p4_unavail],
                threshold=0.8,
                results_dir=Path(tmp),
            )

        self.assertTrue(result.gate_active)
        self.assertEqual(result.threshold, 0.8)
        self.assertEqual(result.total_count, 5)
        self.assertEqual(result.hidden_count, 2)
        self.assertEqual(result.hidden_count, len(result.hidden))
        self.assertEqual([c.index for c in result.visible], [0, 2, 4])
        self.assertEqual([c.text for c in result.visible], ["c0", "c2", "c4"])
        self.assertTrue(all(not c.hidden and c.reason is None for c in result.visible))

        self.assertEqual([c.index for c in result.hidden], [1, 3])
        self.assertEqual([c.text for c in result.hidden], ["c1", "c3"])
        self.assertTrue(
            all(c.hidden and c.reason == HIDDEN_REASON_MEANING for c in result.hidden)
        )

        self.assertEqual(result.all_candidates(include_hidden=False), result.visible)
        merged = result.all_candidates(include_hidden=True)
        self.assertEqual([c.index for c in merged], [0, 1, 2, 3, 4])
        self.assertEqual([c.text for c in merged], ["c0", "c1", "c2", "c3", "c4"])

        # Frozen dataclasses
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.hidden_count = 0  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.visible[0].hidden = True  # type: ignore[misc]

        # JSON-serializable to_dict(include_hidden=False / True)
        d_default = result.to_dict()
        self.assertEqual(
            set(d_default.keys()),
            {"visible", "hidden_count", "total_count", "gate_active", "threshold"},
        )
        self.assertEqual(d_default["hidden_count"], 2)
        self.assertEqual(d_default["total_count"], 5)
        self.assertTrue(d_default["gate_active"])
        self.assertEqual(d_default["threshold"], 0.8)
        self.assertEqual(len(d_default["visible"]), 3)
        json.dumps(d_default)

        d_full = result.to_dict(include_hidden=True)
        self.assertIn("hidden", d_full)
        self.assertEqual(len(d_full["hidden"]), 2)
        self.assertEqual(d_full["hidden"][0]["index"], 1)
        self.assertEqual(d_full["hidden"][0]["reason"], HIDDEN_REASON_MEANING)
        self.assertTrue(d_full["hidden"][0]["hidden"])
        json.dumps(d_full)

    def test_only_meaning_axis_hides_other_axis_failures_stay_visible(self):
        # Support preserved fails via real build_panel (5 kg -> 6 kg)
        support_fail = build_panel("The rig weighs 5 kg.", "The rig weighs 6 kg.")
        self.assertIs(support_fail.entry("Support preserved").value["preserved"], False)

        # Other axes failing while Meaning preserved is not_available or passes
        other_axes_fail_unavail = _panel_with_overrides(
            "The rig weighs 5 kg.",
            "The rig weighs 6 kg.",
            {
                "Move preserved": _ok_axis("Move preserved", {"preserved": False}),
                "Register fit": _ok_axis("Register fit", {"distance": 0.99, "fit": False}),
                "Grammar": _ok_axis("Grammar", {"issues": 3, "ok": False}),
            },
        )
        other_axes_fail_meaning_ok = _panel_with_overrides(
            "The rig weighs 5 kg.",
            "The rig weighs 6 kg.",
            {
                "Move preserved": _ok_axis("Move preserved", {"preserved": False}),
                "Meaning preserved": _ok_axis(MEANING_AXIS, {"entailment": 0.85}),
                "Register fit": _ok_axis("Register fit", {"fit": False}),
                "Grammar": _ok_axis("Grammar", {"ok": False}),
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            _write_g08(Path(tmp), "passed")
            result = filter_candidates(
                ["s-fail", "other-unavail", "other-meaning-ok"],
                [support_fail, other_axes_fail_unavail, other_axes_fail_meaning_ok],
                threshold=0.8,
                results_dir=Path(tmp),
            )

        self.assertTrue(result.gate_active)
        self.assertEqual(result.hidden_count, 0)
        self.assertEqual(len(result.visible), 3)


class FilterProposalIntegrationTest(unittest.TestCase):
    def test_filter_proposal_accepts_real_proposal(self):
        p_ok = _panel_with_overrides(
            "orig", "kept-0", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.9})}
        )
        p_bad = _panel_with_overrides(
            "orig", "kept-1", {MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.2})}
        )
        record = GenerationRunRecord.build(
            prompt="rewrite",
            exemplar_ids=("ex-1",),
            model="fake-model",
            sampling=(SamplingParams(1, 0.5, 0.9, 32), SamplingParams(2, 0.6, 0.9, 32)),
            candidates=("kept-0", "kept-1"),
        )
        proposal = Proposal(
            record=record,
            candidates=("kept-0", "kept-1"),
            panels=(p_ok, p_bad),
            dropped_count=0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            _write_g08(Path(tmp), "passed")
            filtered = filter_proposal(proposal, threshold=0.75, results_dir=Path(tmp))

        self.assertTrue(filtered.gate_active)
        self.assertEqual(filtered.hidden_count, 1)
        self.assertEqual([c.text for c in filtered.visible], ["kept-0"])
        self.assertEqual([c.text for c in filtered.hidden], ["kept-1"])
        self.assertIsInstance(filtered.visible[0], FilteredCandidate)


class ValidationRefusalTest(unittest.TestCase):
    def test_mismatched_lengths_raise_value_error(self):
        panel = build_panel("a", "b")
        with self.assertRaises(ValueError):
            filter_candidates(["a", "b"], [panel], threshold=0.8)

    def test_invalid_thresholds_raise_value_error(self):
        panel = build_panel("a", "b")
        for bad in (True, False, math.nan, math.inf, -math.inf, -0.01, 1.01, "0.5"):
            with self.subTest(threshold=bad):
                with self.assertRaises(ValueError):
                    filter_candidates(["a"], [panel], threshold=bad)  # type: ignore[arg-type]

    def test_non_str_candidate_raises_type_error(self):
        panel = build_panel("a", "b")
        with self.assertRaises(TypeError):
            filter_candidates([123], [panel], threshold=0.8)  # type: ignore[list-item]

    def test_non_panel_raises_type_error(self):
        with self.assertRaises(TypeError):
            filter_candidates(["a"], [{"axes": []}], threshold=0.8)  # type: ignore[list-item]

    def test_non_proposal_raises_type_error(self):
        with self.assertRaises(TypeError):
            filter_proposal({"candidates": ()}, threshold=0.8)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
