"""Unit tests for the AD-01 section move-sequence planner (service.draft_planner)."""

from dataclasses import FrozenInstanceError
import unittest

from analysis.expected_moves import EXPECTED, OPTIONAL, ExpectedMoves
from analysis.transitions import LabelledSection, TransitionStats
from service.draft_planner import PlannedMove, SectionPlan, plan_report, plan_section
from service.source_items import Provenance, SourceItem
from service.source_selection import MoveRequest, lexical_score, select_sources

_PROV = Provenance(source="synthetic", locator=None, recorded_by="test", recorded_at=None)


def _build_models(sections, *, expected_threshold=0.9, optional_threshold=0.1):
    sections = list(sections)
    transitions = TransitionStats.from_sections(sections)
    expected = ExpectedMoves.from_sections(
        sections,
        expected_threshold=expected_threshold,
        optional_threshold=optional_threshold,
    )
    return transitions, expected


class PlanSectionTest(unittest.TestCase):
    def test_deterministic_ordering_from_transitions(self):
        # 5 distinct documents with identical canonical sequence START -> A -> B -> C -> END.
        sections = [
            LabelledSection(f"d{i}", "methods", ("scope", "sampling", "analysis"))
            for i in range(5)
        ]
        transitions, expected = _build_models(sections)

        plan = plan_section("inspection", "methods", transitions, expected)

        self.assertIsInstance(plan, SectionPlan)
        self.assertEqual(plan.genre, "inspection")
        self.assertEqual(plan.section_type, "methods")
        self.assertEqual(plan.section_count, 5)
        self.assertEqual(plan.min_support, 5)
        self.assertFalse(plan.insufficient_support)
        self.assertEqual(plan.omitted_moves, ())
        self.assertEqual(
            plan.moves,
            (
                PlannedMove("scope", EXPECTED, 1.0, 5, 1.0, 5),
                PlannedMove("sampling", EXPECTED, 1.0, 5, 1.0, 5),
                PlannedMove("analysis", EXPECTED, 1.0, 5, 1.0, 5),
            ),
        )
        # Frozen dataclasses.
        with self.assertRaises(FrozenInstanceError):
            plan.genre = "other"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            plan.moves[0].move = "other"  # type: ignore[misc]

    def test_include_optional_false_vs_true_and_excludes_rare(self):
        # 20 documents:
        # - "intro" and "summary" appear in all 20 (rate 1.0 -> EXPECTED)
        # - "caveat" appears in 6/20 (rate 0.3 -> OPTIONAL, documents_with=6 >= 5)
        # - "anecdote" appears in 1/20 (rate 0.05 -> RARE)
        sections = []
        for i in range(20):
            if i < 6:
                moves = ("intro", "caveat", "summary")
            elif i == 6:
                moves = ("intro", "anecdote", "summary")
            else:
                moves = ("intro", "summary")
            sections.append(LabelledSection(f"d{i}", "discussion", moves))
        transitions, expected = _build_models(sections)

        plan_req = plan_section(
            "report", "discussion", transitions, expected, include_optional=False
        )
        self.assertFalse(plan_req.insufficient_support)
        self.assertEqual([m.move for m in plan_req.moves], ["intro", "summary"])
        self.assertEqual([m.role for m in plan_req.moves], [EXPECTED, EXPECTED])
        # Optional and rare moves are excluded by role, not min_support.
        self.assertEqual(plan_req.omitted_moves, ())

        plan_opt = plan_section(
            "report", "discussion", transitions, expected, include_optional=True
        )
        self.assertFalse(plan_opt.insufficient_support)
        # From "intro": summary has prob 13/20 > caveat 6/20, so intro -> summary -> caveat.
        self.assertEqual([m.move for m in plan_opt.moves], ["intro", "summary", "caveat"])
        self.assertEqual([m.role for m in plan_opt.moves], [EXPECTED, EXPECTED, OPTIONAL])
        self.assertEqual(plan_opt.omitted_moves, ())
        # "anecdote" is RARE and never included.
        self.assertNotIn("anecdote", [m.move for m in plan_opt.moves])

    def test_min_support_filtering_and_omitted_moves_sorted(self):
        # 10 documents:
        # - "core" in all 10 (EXPECTED, docs=10)
        # - "zeta_opt" in 4 docs (OPTIONAL, rate=0.4, docs=4 < 5)
        # - "alpha_opt" in 3 docs (OPTIONAL, rate=0.3, docs=3 < 5)
        sections = []
        for i in range(10):
            moves = ["core"]
            if i < 4:
                moves.append("zeta_opt")
            if i < 3:
                moves.append("alpha_opt")
            sections.append(LabelledSection(f"d{i}", "results", tuple(moves)))
        transitions, expected = _build_models(sections)

        plan = plan_section(
            "report", "results", transitions, expected, include_optional=True, min_support=5
        )
        self.assertFalse(plan.insufficient_support)
        self.assertEqual([m.move for m in plan.moves], ["core"])
        self.assertEqual(plan.omitted_moves, ("alpha_opt", "zeta_opt"))

        # Lowering min_support to 3 brings both optional moves in.
        plan_low = plan_section(
            "report", "results", transitions, expected, include_optional=True, min_support=3
        )
        self.assertEqual(plan_low.omitted_moves, ())
        self.assertEqual(set(m.move for m in plan_low.moves), {"core", "alpha_opt", "zeta_opt"})

    def test_insufficient_support_unknown_and_low_support_section(self):
        # Only 3 documents for "appendix".
        sections = [
            LabelledSection(f"d{i}", "appendix", ("table", "notes")) for i in range(3)
        ]
        transitions, expected = _build_models(sections)

        unknown = plan_section("report", "missing_section", transitions, expected)
        self.assertTrue(unknown.insufficient_support)
        self.assertEqual(unknown.moves, ())
        self.assertEqual(unknown.section_count, 0)
        self.assertEqual(unknown.omitted_moves, ())

        low = plan_section("report", "appendix", transitions, expected, min_support=5)
        self.assertTrue(low.insufficient_support)
        self.assertEqual(low.moves, ())
        self.assertEqual(low.section_count, 3)
        self.assertEqual(low.omitted_moves, ("notes", "table"))

    def test_insufficient_support_when_docs_below_min_support_despite_section_count(self):
        # 6 sections, all from only 2 distinct documents -> section_count=6 >= 5,
        # but documents_with=2 < 5, so no supported candidate moves exist.
        sections = [
            LabelledSection(f"d{i % 2}", "notes", ("claim", "evidence")) for i in range(6)
        ]
        transitions, expected = _build_models(sections)

        plan = plan_section("report", "notes", transitions, expected, min_support=5)
        self.assertTrue(plan.insufficient_support)
        self.assertEqual(plan.section_count, 6)
        self.assertEqual(plan.moves, ())
        self.assertEqual(plan.omitted_moves, ("claim", "evidence"))

    def test_max_moves_cap(self):
        sections = [
            LabelledSection(f"d{i}", "methods", ("m1", "m2", "m3", "m4")) for i in range(5)
        ]
        transitions, expected = _build_models(sections)

        plan = plan_section("report", "methods", transitions, expected, max_moves=2)
        self.assertFalse(plan.insufficient_support)
        self.assertEqual([m.move for m in plan.moves], ["m1", "m2"])
        self.assertEqual(plan.omitted_moves, ())

    def test_tie_breaking_support_then_presence_rate_then_lex(self):
        # 1) Tie on transition_probability, broken by transition_support:
        #    From START, "b_move" and "a_move" both have probability 0.5 (6/12 each),
        #    but "b_move" has support=6 docs while "a_move" has support=3 docs (2 sections each).
        #    Both have presence_rate=1.0 (every section contains both).
        sections = []
        for i in range(6):
            sections.append(LabelledSection(f"doc_b_{i}", "sec", ("b_move", "a_move")))
        for i in range(3):
            sections.append(LabelledSection(f"doc_a_{i}", "sec", ("a_move", "b_move")))
            sections.append(LabelledSection(f"doc_a_{i}", "sec", ("a_move", "b_move")))
        transitions, expected = _build_models(sections)
        plan = plan_section("report", "sec", transitions, expected, min_support=5)
        self.assertEqual([m.move for m in plan.moves], ["b_move", "a_move"])
        self.assertAlmostEqual(plan.moves[0].transition_probability, 0.5)
        self.assertEqual(plan.moves[0].transition_support, 6)

        # 2) Tie on transition_probability, transition_support, and presence_rate,
        #    broken by lexicographical order (ascending):
        sec_lex = [
            LabelledSection(f"d{i}", "lex", ("b_move", "a_move")) for i in range(5)
        ] + [
            LabelledSection(f"d{i + 5}", "lex", ("a_move", "b_move")) for i in range(5)
        ]
        tr_lex, exp_lex = _build_models(sec_lex)
        plan_lex = plan_section("report", "lex", tr_lex, exp_lex, min_support=5)
        # START -> a_move (prob 0.5, supp 5, rate 1.0) vs START -> b_move (prob 0.5, supp 5, rate 1.0)
        # Lexicographical tie-break picks "a_move" first.
        self.assertEqual([m.move for m in plan_lex.moves], ["a_move", "b_move"])

        # 3) Tie on transition_probability and transition_support, broken by presence_rate:
        #    - 5 docs: ("z_high",)  -> START->z_high: 5/10, supp=5
        #    - 5 docs: ("a_low", "z_high") -> START->a_low: 5/10, supp=5
        #    z_high has rate 1.0 (EXPECTED), a_low has rate 0.5 (OPTIONAL, docs=5).
        #    With include_optional=True, z_high beats a_low on presence_rate despite "z" > "a".
        sec_rate = [
            LabelledSection(f"d{i}", "rate_tie", ("z_high",)) for i in range(5)
        ] + [
            LabelledSection(f"d{i + 5}", "rate_tie", ("a_low", "z_high")) for i in range(5)
        ]
        tr_rate, exp_rate = _build_models(sec_rate)
        plan_rate = plan_section(
            "report", "rate_tie", tr_rate, exp_rate, include_optional=True, min_support=5
        )
        self.assertEqual([m.move for m in plan_rate.moves], ["z_high", "a_low"])
        self.assertAlmostEqual(plan_rate.moves[0].presence_rate, 1.0)
        self.assertAlmostEqual(plan_rate.moves[1].presence_rate, 0.5)

    def test_to_move_requests_and_select_sources_compatibility(self):
        sections = [
            LabelledSection(f"d{i}", "findings", ("measurement", "conclusion"))
            for i in range(5)
        ]
        transitions, expected = _build_models(sections)
        plan = plan_section("inspection", "findings", transitions, expected)

        reqs = plan.to_move_requests()
        self.assertEqual(
            reqs,
            (
                MoveRequest("measurement", "findings: measurement"),
                MoveRequest("conclusion", "findings: conclusion"),
            ),
        )

        custom = plan.to_move_requests(lambda m: f"evidence for {m}")
        self.assertEqual(
            custom,
            (
                MoveRequest("measurement", "evidence for measurement"),
                MoveRequest("conclusion", "evidence for conclusion"),
            ),
        )

        items = [
            SourceItem("s1", "observation", "measurement of deflection was 12 mm", (), _PROV),
            SourceItem("s2", "observation", "conclusion recommends repair", (), _PROV),
        ]
        report = select_sources(reqs, items, lexical_score, k=1, min_score=0.1)
        self.assertEqual([m.move for m in report.moves], ["measurement", "conclusion"])
        self.assertEqual(report.moves[0].selected[0].item_id, "s1")
        self.assertEqual(report.moves[1].selected[0].item_id, "s2")
        self.assertEqual(report.unused_ids, ())

        # Empty plan yields empty tuple.
        empty_plan = plan_section("inspection", "unknown", transitions, expected)
        self.assertEqual(empty_plan.to_move_requests(), ())

        # Invalid query_for_move.
        with self.assertRaises(TypeError):
            plan.to_move_requests("not_callable")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            plan.to_move_requests(lambda _m: "   ")

    def test_plan_report_multi_section(self):
        sections = [
            LabelledSection(f"d{i}", "intro", ("context", "purpose")) for i in range(5)
        ] + [
            LabelledSection(f"d{i}", "methods", ("setup", "test")) for i in range(5)
        ] + [
            LabelledSection(f"d{i}", "appendix", ("extra",)) for i in range(2)
        ]
        transitions, expected = _build_models(sections)

        plans = plan_report(
            "inspection", ("intro", "methods", "appendix"), transitions, expected
        )
        self.assertEqual(len(plans), 3)
        self.assertEqual([p.section_type for p in plans], ["intro", "methods", "appendix"])
        self.assertEqual([m.move for m in plans[0].moves], ["context", "purpose"])
        self.assertEqual([m.move for m in plans[1].moves], ["setup", "test"])
        self.assertTrue(plans[2].insufficient_support)
        self.assertEqual(plans[2].moves, ())

    def test_input_validation(self):
        sections = [LabelledSection(f"d{i}", "methods", ("a",)) for i in range(5)]
        transitions, expected = _build_models(sections)

        # Bad genre / section_type.
        for bad in ("", "   ", None, 123):
            with self.assertRaises(ValueError):
                plan_section(bad, "methods", transitions, expected)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                plan_section("report", bad, transitions, expected)  # type: ignore[arg-type]

        # Bad transitions / expected.
        with self.assertRaises(TypeError):
            plan_section("report", "methods", {}, expected)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            plan_section("report", "methods", transitions, {})  # type: ignore[arg-type]

        # Bad include_optional.
        for bad_opt in (1, 0, "true", None):
            with self.assertRaises(TypeError):
                plan_section(
                    "report", "methods", transitions, expected, include_optional=bad_opt  # type: ignore[arg-type]
                )

        # Bad min_support (rejects bool, non-int, < 1).
        for bad_sup in (True, False, 0, -1, 1.5, "5"):
            with self.assertRaises(ValueError):
                plan_section(
                    "report", "methods", transitions, expected, min_support=bad_sup  # type: ignore[arg-type]
                )

        # Bad max_moves (rejects bool, non-int, < 1).
        for bad_max in (True, False, 0, -2, 2.5, "2"):
            with self.assertRaises(ValueError):
                plan_section(
                    "report", "methods", transitions, expected, max_moves=bad_max  # type: ignore[arg-type]
                )

        # Bad section_types for plan_report.
        with self.assertRaises(ValueError):
            plan_report("report", (), transitions, expected)
        with self.assertRaises(ValueError):
            plan_report("report", [], transitions, expected)
        with self.assertRaises(TypeError):
            plan_report("report", "methods", transitions, expected)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            plan_report("report", 123, transitions, expected)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
