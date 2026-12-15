"""Offline unit tests for VF-09 critic rerank for generation (R313/A372).

All tests run offline with zero network calls and zero skips, using real
VerificationPanel/AxisEntry/build_panel instances, real FilteredProposal /
filter_candidates / filter_proposal (VF-08), real generation.propose.Proposal
(GE-03), and scripts/lint_no_aggregate.py (VF-10).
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
from scripts import lint_no_aggregate
from service.proposal_filter import (
    G08_GATE,
    MEANING_AXIS,
    FilteredCandidate,
    FilteredProposal,
    filter_candidates,
)
from service.proposal_rerank import (
    MOVE_AXIS,
    ORDERING_KIND,
    ORDERING_NOTE,
    REGISTER_AXIS,
    RERANK_CRITERIA,
    RankedCandidate,
    RerankedProposal,
    extract_move_fit,
    extract_register_fit,
    rerank_filtered,
    rerank_proposal,
)
from service.verify_panel import (
    ARCHITECTURE_ANCHOR,
    METHODS_DOC,
    AxisEntry,
    VerificationPanel,
    build_panel,
)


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


def _panel_with(
    original: str = "The rig weighs 5 kg.",
    candidate: str = "The rig weighs 5 kg.",
    overrides: dict[str, AxisEntry] | None = None,
) -> VerificationPanel:
    base = build_panel(original, candidate)
    if not overrides:
        return base
    axes = tuple(overrides.get(entry.axis, entry) for entry in base.axes)
    return VerificationPanel(axes=axes, methods=base.methods)


def _write_g08(directory: Path, verdict_line: str) -> Path:
    path = directory / f"{G08_GATE}.md"
    path.write_text(
        f"# Gate {G08_GATE}\n\n## Verdict\n\n{verdict_line}\n",
        encoding="utf-8",
    )
    return path


def _make_proposal(
    candidates: tuple[str, ...],
    panels: tuple[VerificationPanel, ...],
) -> Proposal:
    sampling = tuple(
        SamplingParams(seed=i + 1, temperature=0.5, top_p=0.9, max_tokens=32)
        for i in range(max(len(candidates), 1))
    )
    record = GenerationRunRecord.build(
        prompt="rewrite passage",
        exemplar_ids=("ex-1",),
        model="fake-model",
        sampling=sampling[: len(candidates)] if candidates else sampling[:1],
        candidates=candidates if candidates else ("placeholder",),
    )
    return Proposal(
        record=record,
        candidates=candidates,
        panels=panels,
        dropped_count=0,
    )


class ExtractMoveFitTest(unittest.TestCase):
    def test_absent_or_unavailable_returns_none_pair(self):
        empty_panel = VerificationPanel(axes=(), methods=(METHODS_DOC,))
        self.assertEqual(extract_move_fit(empty_panel), (None, None))
        default_panel = build_panel("orig", "cand")
        self.assertEqual(extract_move_fit(default_panel), (None, None))

    def test_valid_move_axis_values(self):
        panel_true = _panel_with(
            overrides={MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.87})}
        )
        self.assertEqual(extract_move_fit(panel_true), (True, 0.87))

        panel_false = _panel_with(
            overrides={MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": False, "confidence": 0})}
        )
        self.assertEqual(extract_move_fit(panel_false), (False, 0.0))

        panel_one = _panel_with(
            overrides={MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 1})}
        )
        self.assertEqual(extract_move_fit(panel_one), (True, 1.0))

    def test_malformed_move_values_safely_none(self):
        cases = [
            ({"preserved": "yes", "confidence": 0.5}, (None, 0.5)),
            ({"preserved": 1, "confidence": 0.5}, (None, 0.5)),
            ({"preserved": True, "confidence": True}, (True, None)),
            ({"preserved": True, "confidence": False}, (True, None)),
            ({"preserved": True, "confidence": math.nan}, (True, None)),
            ({"preserved": True, "confidence": math.inf}, (True, None)),
            ({"preserved": True, "confidence": -math.inf}, (True, None)),
            ({"preserved": True, "confidence": -0.01}, (True, None)),
            ({"preserved": True, "confidence": 1.01}, (True, None)),
            ({"preserved": True, "confidence": "0.8"}, (True, None)),
            ({}, (None, None)),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                panel = _panel_with(overrides={MOVE_AXIS: _ok_axis(MOVE_AXIS, value)})
                self.assertEqual(extract_move_fit(panel), expected)

    def test_non_dict_or_wrong_type(self):
        bad_entry = AxisEntry(
            axis=MOVE_AXIS,
            status="ok",
            value="bad",  # type: ignore[arg-type]
            confidence="test",
            method_link=ARCHITECTURE_ANCHOR,
            implementation=None,
            note="bad",
        )
        self.assertEqual(extract_move_fit(_panel_with(overrides={MOVE_AXIS: bad_entry})), (None, None))
        with self.assertRaises(TypeError):
            extract_move_fit({"axes": ()})  # type: ignore[arg-type]


class ExtractRegisterFitTest(unittest.TestCase):
    def test_absent_or_unavailable_returns_none_pair(self):
        empty_panel = VerificationPanel(axes=(), methods=(METHODS_DOC,))
        self.assertEqual(extract_register_fit(empty_panel), (None, None))
        default_panel = build_panel("orig", "cand")
        self.assertEqual(extract_register_fit(default_panel), (None, None))

    def test_distance_after_and_computed_improvement(self):
        panel = _panel_with(
            overrides={
                REGISTER_AXIS: _ok_axis(
                    REGISTER_AXIS,
                    {"distance_before": 0.45, "distance_after": 0.20},
                )
            }
        )
        dist, impr = extract_register_fit(panel)
        self.assertAlmostEqual(dist, 0.20)
        self.assertAlmostEqual(impr, 0.25)

    def test_distance_fallback_and_explicit_improvement(self):
        panel = _panel_with(
            overrides={
                REGISTER_AXIS: _ok_axis(
                    REGISTER_AXIS,
                    {"distance": 0.3, "improvement": -0.05},
                )
            }
        )
        dist, impr = extract_register_fit(panel)
        self.assertAlmostEqual(dist, 0.3)
        self.assertAlmostEqual(impr, -0.05)

    def test_distance_after_takes_precedence_over_distance(self):
        panel = _panel_with(
            overrides={
                REGISTER_AXIS: _ok_axis(
                    REGISTER_AXIS,
                    {"distance_after": 0.12, "distance": 0.99},
                )
            }
        )
        dist, impr = extract_register_fit(panel)
        self.assertAlmostEqual(dist, 0.12)
        self.assertIsNone(impr)

    def test_malformed_register_values_safely_none(self):
        cases = [
            ({"distance_after": -0.1, "improvement": math.nan}, (None, None)),
            ({"distance_after": math.nan, "distance_before": 0.5}, (None, None)),
            ({"distance_after": math.inf, "distance_before": 0.5}, (None, None)),
            ({"distance_after": True, "improvement": False}, (None, None)),
            ({"distance": -1.0, "improvement": math.inf}, (None, None)),
            ({"distance": "0.2", "improvement": "-0.1"}, (None, None)),
            ({"distance_before": -0.2, "distance_after": 0.1}, (0.1, None)),
            ({"distance_before": 0.5, "distance_after": 0.0}, (0.0, 0.5)),
            ({}, (None, None)),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                panel = _panel_with(overrides={REGISTER_AXIS: _ok_axis(REGISTER_AXIS, value)})
                self.assertEqual(extract_register_fit(panel), expected)

    def test_non_dict_or_wrong_type(self):
        bad_entry = AxisEntry(
            axis=REGISTER_AXIS,
            status="ok",
            value=123,  # type: ignore[arg-type]
            confidence="test",
            method_link=ARCHITECTURE_ANCHOR,
            implementation=None,
            note="bad",
        )
        self.assertEqual(
            extract_register_fit(_panel_with(overrides={REGISTER_AXIS: bad_entry})),
            (None, None),
        )
        with self.assertRaises(TypeError):
            extract_register_fit("not-a-panel")  # type: ignore[arg-type]


class RerankOrderingTest(unittest.TestCase):
    def test_lexicographic_move_preserved_tier_true_none_false(self):
        # Even if False has better register distance, True > None > False strictly (no score combining).
        p_false = _panel_with(
            overrides={
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": False, "confidence": 0.99}),
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_after": 0.01}),
            }
        )
        p_none = _panel_with(
            overrides={
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_after": 0.50}),
            }
        )
        p_true = _panel_with(
            overrides={
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.10}),
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_after": 0.90}),
            }
        )
        filtered = filter_candidates(["c-false", "c-none", "c-true"], [p_false, p_none, p_true], threshold=0.8)
        reranked = rerank_filtered(filtered)

        self.assertEqual([rc.candidate.text for rc in reranked.visible], ["c-true", "c-none", "c-false"])
        self.assertEqual([rc.rank for rc in reranked.visible], [1, 2, 3])
        self.assertEqual([rc.move_preserved for rc in reranked.visible], [True, None, False])

    def test_move_confidence_descending_then_none(self):
        p_none_conf = _panel_with(overrides={MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True})})
        p_low = _panel_with(
            overrides={MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.6})}
        )
        p_high = _panel_with(
            overrides={MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.9})}
        )
        filtered = filter_candidates(["none-conf", "low", "high"], [p_none_conf, p_low, p_high], threshold=0.8)
        reranked = rerank_filtered(filtered)

        self.assertEqual([rc.candidate.text for rc in reranked.visible], ["high", "low", "none-conf"])
        self.assertEqual([rc.move_confidence for rc in reranked.visible], [0.9, 0.6, None])
        self.assertEqual([rc.rank for rc in reranked.visible], [1, 2, 3])

    def test_register_distance_ascending_then_none(self):
        p_none_dist = _panel_with(
            overrides={MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.8})}
        )
        p_far = _panel_with(
            overrides={
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.8}),
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_after": 0.40}),
            }
        )
        p_close = _panel_with(
            overrides={
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.8}),
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_after": 0.15}),
            }
        )
        filtered = filter_candidates(["none-dist", "far", "close"], [p_none_dist, p_far, p_close], threshold=0.8)
        reranked = rerank_filtered(filtered)

        self.assertEqual([rc.candidate.text for rc in reranked.visible], ["close", "far", "none-dist"])
        self.assertEqual([rc.register_distance for rc in reranked.visible], [0.15, 0.40, None])

    def test_register_improvement_descending_then_index_ascending(self):
        p_idx0_no_impr = _panel_with(
            overrides={
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.8}),
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_after": 0.2}),
            }
        )
        p_idx1_small_impr = _panel_with(
            overrides={
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.8}),
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_before": 0.3, "distance_after": 0.2}),
            }
        )
        p_idx2_big_impr = _panel_with(
            overrides={
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.8}),
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_before": 0.6, "distance_after": 0.2}),
            }
        )
        p_idx3_tie_big = _panel_with(
            overrides={
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.8}),
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_before": 0.6, "distance_after": 0.2}),
            }
        )
        filtered = filter_candidates(
            ["c0-no-impr", "c1-small", "c2-big-a", "c3-big-b"],
            [p_idx0_no_impr, p_idx1_small_impr, p_idx2_big_impr, p_idx3_tie_big],
            threshold=0.8,
        )
        reranked = rerank_filtered(filtered)

        self.assertEqual(
            [rc.candidate.text for rc in reranked.visible],
            ["c2-big-a", "c3-big-b", "c1-small", "c0-no-impr"],
        )
        self.assertEqual([rc.candidate.index for rc in reranked.visible], [2, 3, 1, 0])
        self.assertEqual([rc.rank for rc in reranked.visible], [1, 2, 3, 4])

    def test_default_build_panel_preserves_exact_original_order(self):
        panels = [
            build_panel("orig", "first"),
            build_panel("orig", "second"),
            build_panel("orig", "third"),
        ]
        filtered = filter_candidates(["first", "second", "third"], panels, threshold=0.8)
        reranked = rerank_filtered(filtered)

        self.assertEqual([rc.candidate.text for rc in reranked.visible], ["first", "second", "third"])
        self.assertEqual([rc.candidate.index for rc in reranked.visible], [0, 1, 2])
        self.assertEqual([rc.rank for rc in reranked.visible], [1, 2, 3])
        for rc in reranked.visible:
            self.assertIsNone(rc.move_preserved)
            self.assertIsNone(rc.move_confidence)
            self.assertIsNone(rc.register_distance)
            self.assertIsNone(rc.register_improvement)


class FilterSubjectAndSerializationTest(unittest.TestCase):
    def test_subject_to_vf08_filter_with_g08_passed(self):
        # c0 has strong move & register fit but fails meaning preservation -> must stay hidden!
        p0_hidden_strong = _panel_with(
            overrides={
                MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.20}),
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.99}),
                REGISTER_AXIS: _ok_axis(REGISTER_AXIS, {"distance_before": 0.9, "distance_after": 0.01}),
            }
        )
        p1_vis_worse = _panel_with(
            overrides={
                MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.90}),
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": False, "confidence": 0.5}),
            }
        )
        p2_vis_better = _panel_with(
            overrides={
                MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.85}),
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.75}),
            }
        )
        p3_hidden_second = _panel_with(
            overrides={
                MEANING_AXIS: _ok_axis(MEANING_AXIS, {"preserved": False}),
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.95}),
            }
        )
        proposal = _make_proposal(
            ("c0-hidden-strong", "c1-vis-worse", "c2-vis-better", "c3-hidden-second"),
            (p0_hidden_strong, p1_vis_worse, p2_vis_better, p3_hidden_second),
        )

        with tempfile.TemporaryDirectory() as tmp:
            _write_g08(Path(tmp), "passed")
            reranked = rerank_proposal(proposal, threshold=0.8, results_dir=Path(tmp))

        self.assertIsInstance(reranked, RerankedProposal)
        self.assertTrue(reranked.gate_active)
        self.assertEqual(reranked.threshold, 0.8)
        self.assertEqual(reranked.hidden_count, 2)
        self.assertEqual(reranked.total_count, 4)

        # Only visible candidates are reranked; hidden candidates never promoted
        self.assertEqual([rc.candidate.text for rc in reranked.visible], ["c2-vis-better", "c1-vis-worse"])
        self.assertEqual([rc.rank for rc in reranked.visible], [1, 2])
        self.assertEqual([fc.text for fc in reranked.hidden], ["c0-hidden-strong", "c3-hidden-second"])
        self.assertEqual([fc.index for fc in reranked.hidden], [0, 3])

        # all_candidates(include_hidden=False/True)
        vis_only = reranked.all_candidates(include_hidden=False)
        self.assertEqual([fc.text for fc in vis_only], ["c2-vis-better", "c1-vis-worse"])
        all_cands = reranked.all_candidates(include_hidden=True)
        self.assertEqual(
            [fc.text for fc in all_cands],
            ["c2-vis-better", "c1-vis-worse", "c0-hidden-strong", "c3-hidden-second"],
        )
        self.assertTrue(all(isinstance(fc, FilteredCandidate) for fc in all_cands))

        # Ordering metadata (I5 / I8)
        self.assertEqual(reranked.ordering_kind, ORDERING_KIND)
        self.assertEqual(reranked.ordering_kind, "default")
        self.assertEqual(reranked.criteria, RERANK_CRITERIA)
        self.assertEqual(reranked.note, ORDERING_NOTE)
        self.assertIn("not a verdict", reranked.note.lower())

        # Frozen dataclasses
        with self.assertRaises(dataclasses.FrozenInstanceError):
            reranked.hidden_count = 0  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            reranked.visible[0].rank = 99  # type: ignore[misc]

        # to_dict(include_hidden=False / True)
        d_default = reranked.to_dict()
        self.assertNotIn("hidden", d_default)
        self.assertEqual(d_default["ordering_kind"], "default")
        self.assertEqual(d_default["criteria"], list(RERANK_CRITERIA))
        self.assertEqual(d_default["note"], ORDERING_NOTE)
        self.assertEqual(d_default["hidden_count"], 2)
        self.assertEqual(d_default["total_count"], 4)
        self.assertTrue(d_default["gate_active"])
        self.assertEqual(d_default["threshold"], 0.8)
        self.assertEqual(len(d_default["visible"]), 2)
        self.assertEqual(d_default["visible"][0]["rank"], 1)
        json.dumps(d_default)

        d_full = reranked.to_dict(include_hidden=True)
        self.assertIn("hidden", d_full)
        self.assertEqual(len(d_full["hidden"]), 2)
        self.assertEqual([h["index"] for h in d_full["hidden"]], [0, 3])
        json.dumps(d_full)

    def test_g08_not_passed_keeps_all_visible_and_reranks(self):
        p0_low_meaning_strong_move = _panel_with(
            overrides={
                MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.1}),
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": True, "confidence": 0.9}),
            }
        )
        p1_high_meaning_weak_move = _panel_with(
            overrides={
                MEANING_AXIS: _ok_axis(MEANING_AXIS, {"entailment": 0.95}),
                MOVE_AXIS: _ok_axis(MOVE_AXIS, {"preserved": False, "confidence": 0.9}),
            }
        )
        proposal = _make_proposal(
            ("c0", "c1"),
            (p0_low_meaning_strong_move, p1_high_meaning_weak_move),
        )
        with tempfile.TemporaryDirectory() as tmp:
            _write_g08(Path(tmp), "pending")
            reranked = rerank_proposal(proposal, threshold=0.8, results_dir=Path(tmp))

        self.assertFalse(reranked.gate_active)
        self.assertEqual(reranked.hidden_count, 0)
        self.assertEqual(reranked.hidden, ())
        self.assertEqual([rc.candidate.text for rc in reranked.visible], ["c0", "c1"])
        self.assertEqual([rc.rank for rc in reranked.visible], [1, 2])


class ValidationAndLintTest(unittest.TestCase):
    def test_empty_candidate_list(self):
        filtered = filter_candidates([], [], threshold=0.8)
        reranked = rerank_filtered(filtered)
        self.assertEqual(reranked.visible, ())
        self.assertEqual(reranked.hidden, ())
        self.assertEqual(reranked.hidden_count, 0)
        self.assertEqual(reranked.total_count, 0)
        self.assertEqual(reranked.all_candidates(include_hidden=True), ())
        self.assertEqual(reranked.ordering_kind, "default")

    def test_wrong_types_raise_type_error(self):
        with self.assertRaises(TypeError):
            rerank_filtered({"visible": ()})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rerank_proposal({"candidates": ()}, threshold=0.8)  # type: ignore[arg-type]

    def test_lint_no_aggregate_has_zero_findings_on_proposal_rerank(self):
        target = Path(__file__).resolve().parent.parent / "service" / "proposal_rerank.py"
        source = target.read_text(encoding="utf-8")
        self.assertEqual(lint_no_aggregate.findings(source, str(target)), [])


if __name__ == "__main__":
    unittest.main()
