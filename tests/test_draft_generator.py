"""Unit tests for AD-03 per-move draft generation (service.draft_generator).

All data is synthetic and offline; uses a deterministic in-memory LLMClient transport.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import io
import json
import math
import unittest

from analysis.exemplar_index import CrossLevelError, ExemplarIndex, IndexedPassage
from analysis.expected_moves import ExpectedMoves
from analysis.transitions import LabelledSection, TransitionStats
from generation.exemplars import Exemplar
from generation.llm_client import LLMClient
from generation.run_record import GenerationRunRecord, SamplingParams, replay
from service.draft_assembly import AssembledDraft
from service.draft_generator import (
    GeneratedDraft,
    GeneratedMove,
    GeneratedSection,
    generate_draft,
    generate_section,
    render_move_prompt,
)
from service.draft_planner import SectionPlan, plan_section
from service.source_items import Provenance, SourceItem

_PROV = Provenance(
    source="synthetic-log",
    locator="row-1",
    recorded_by="test",
    recorded_at=None,
)

_SAMPLING = SamplingParams(seed=42, temperature=0.0, top_p=1.0, max_tokens=128)


class _FakeTransport:
    """Deterministic offline urllib-like transport for LLMClient."""

    def __init__(self, responder):
        self._responder = responder
        self.prompts: list[str] = []
        self.payloads: list[dict] = []

    def __call__(self, request):
        payload = json.loads(request.data.decode("utf-8"))
        self.payloads.append(payload)
        prompt = payload["messages"][0]["content"]
        self.prompts.append(prompt)
        content = self._responder(prompt, payload)
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        return io.BytesIO(body)


def _make_client(responder) -> tuple[LLMClient, _FakeTransport]:
    transport = _FakeTransport(responder)
    client = LLMClient("http://127.0.0.1:8000/v1", "synthetic-local-7b", transport=transport)
    return client, transport


def _make_plan(genre: str = "inspection", section_type: str = "results") -> SectionPlan:
    sections = [
        LabelledSection(f"d{i}", section_type, ("scope", "finding"))
        for i in range(5)
    ]
    transitions = TransitionStats.from_sections(sections)
    expected = ExpectedMoves.from_sections(sections)
    return plan_section(genre, section_type, transitions, expected)


def _make_unsupported_plan(
    genre: str = "inspection", section_type: str = "appendix"
) -> SectionPlan:
    sections = [LabelledSection("d0", section_type, ("note",))]
    transitions = TransitionStats.from_sections(sections)
    expected = ExpectedMoves.from_sections(sections)
    return plan_section(genre, section_type, transitions, expected, min_support=5)


def _make_items() -> tuple[SourceItem, ...]:
    return (
        SourceItem(
            id="src-scope",
            type="observation",
            content="Scope covers concrete beam inspection in sector A.",
            units=(),
            provenance=_PROV,
        ),
        SourceItem(
            id="src-finding",
            type="measurement",
            content="Finding shows crack width of 12.5 mm along beam B1.",
            units=("mm",),
            provenance=_PROV,
        ),
    )


def _make_exemplar_index() -> ExemplarIndex:
    return ExemplarIndex.from_passages(
        [
            IndexedPassage(
                id="ex-cur",
                document_id="doc-current",
                genre="inspection",
                section_type="results",
                move="scope",
                level="sentence",
                text="Current doc scope sentence that must be excluded.",
                vector=(1.0, 0.0),
            ),
            IndexedPassage(
                id="ex-scope-1",
                document_id="doc-other-1",
                genre="inspection",
                section_type="results",
                move="scope",
                level="sentence",
                text="Other doc scope exemplar one.",
                vector=(0.95, 0.05),
            ),
            IndexedPassage(
                id="ex-scope-2",
                document_id="doc-other-1",
                genre="inspection",
                section_type="results",
                move="scope",
                level="sentence",
                text="Second exemplar from same doc-other-1.",
                vector=(0.90, 0.10),
            ),
            IndexedPassage(
                id="ex-scope-3",
                document_id="doc-other-2",
                genre="inspection",
                section_type="results",
                move="scope",
                level="sentence",
                text="Other doc scope exemplar from doc-other-2.",
                vector=(0.85, 0.15),
            ),
            IndexedPassage(
                id="ex-finding-1",
                document_id="doc-other-2",
                genre="inspection",
                section_type="results",
                move="finding",
                level="sentence",
                text="Measured crack width reached 10 mm.",
                vector=(0.0, 1.0),
            ),
        ]
    )


class DraftGeneratorEndToEndTest(unittest.TestCase):
    def test_end_to_end_pipeline_and_frozen_types(self):
        plan = _make_plan()
        items = _make_items()
        index = _make_exemplar_index()

        def responder(prompt: str, _payload: dict) -> str:
            if "Target move: scope" in prompt:
                return "  The inspection scope covers concrete beam B1 in sector A.  "
            return "Measured crack width was 12.5 mm along beam B1."

        client, transport = _make_client(responder)
        vectors = {"scope": (1.0, 0.0), "finding": (0.0, 1.0)}

        draft = generate_draft(
            [plan],
            headings=["Inspection Results"],
            items=items,
            client=client,
            sampling=_SAMPLING,
            min_source_score=0.1,
            exemplar_index=index,
            query_vector_for_move=vectors.__getitem__,
            query_level="sentence",
            current_document_id="doc-current",
            exemplar_limit=2,
            max_exemplars_per_document=1,
        )

        self.assertIsInstance(draft, GeneratedDraft)
        self.assertEqual(draft.genre, "inspection")
        self.assertEqual(len(draft.sections), 1)
        self.assertEqual(len(transport.prompts), 2)

        sec = draft.sections[0]
        self.assertIsInstance(sec, GeneratedSection)
        self.assertEqual(sec.heading, "Inspection Results")
        self.assertEqual(sec.section_type, "results")
        self.assertFalse(sec.insufficient_support)
        self.assertEqual([m.move for m in sec.moves], ["scope", "finding"])

        scope_move, finding_move = sec.moves
        self.assertIsInstance(scope_move, GeneratedMove)
        self.assertEqual(scope_move.source_ids, ("src-scope",))
        self.assertEqual(finding_move.source_ids, ("src-finding",))
        # Current document excluded; max_exemplars_per_document=1 skips ex-scope-2.
        self.assertEqual(scope_move.exemplar_ids, ("ex-scope-1", "ex-scope-3"))
        self.assertEqual(finding_move.exemplar_ids, ("ex-finding-1",))
        self.assertNotIn("ex-cur", scope_move.exemplar_ids)
        self.assertNotIn("Current doc scope sentence", transport.prompts[0])

        # Grounding and quantities
        self.assertEqual(draft.total_flagged_sentences, 0)
        self.assertEqual(len(draft.grounding_reports), 2)
        self.assertEqual(len(draft.run_records), 2)

        # Assembly invariants (I5: draft status, provenance=machine)
        self.assertIsInstance(draft.assembled, AssembledDraft)
        self.assertEqual(draft.assembled.status, "draft")
        self.assertEqual(len(draft.assembled.blocks), 2)
        self.assertTrue(all(b.provenance == "machine" for b in draft.assembled.blocks))
        self.assertIn("## Inspection Results", draft.assembled.markdown)
        self.assertIn("12.5 mm", draft.assembled.markdown)
        self.assertIsNotNone(draft.assembled.quantity_checks)
        assert draft.assembled.quantity_checks is not None
        self.assertTrue(all(len(qc.unmatched) == 0 for qc in draft.assembled.quantity_checks))

        # Frozen dataclasses
        with self.assertRaises(FrozenInstanceError):
            draft.genre = "other"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            sec.heading = "other"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            scope_move.text = "other"  # type: ignore[misc]

    def test_run_record_replayability(self):
        plan = _make_plan()
        items = _make_items()
        index = _make_exemplar_index()

        def responder(prompt: str, _payload: dict) -> str:
            if "Target move: scope" in prompt:
                return "Scope statement for replay test."
            return "Finding statement with 12.5 mm for replay test."

        client, _ = _make_client(responder)
        vectors = {"scope": (1.0, 0.0), "finding": (0.0, 1.0)}
        draft = generate_draft(
            [plan],
            items=items,
            client=client,
            sampling=_SAMPLING,
            exemplar_index=index,
            query_vector_for_move=vectors.__getitem__,
            current_document_id="doc-current",
        )

        # Default heading falls back to plan.section_type.
        self.assertEqual(draft.sections[0].heading, "results")

        replay_client, _ = _make_client(responder)

        def generate_fn(
            prompt: str, _exemplar_ids: tuple, _model: str, sampling: SamplingParams
        ) -> str:
            return replay_client.complete(prompt, sampling).strip()

        for rec in draft.run_records:
            self.assertIsInstance(rec, GenerationRunRecord)
            self.assertEqual(rec.model, "synthetic-local-7b")
            self.assertTrue(replay(rec, generate_fn))

    def test_unlinked_sentences_flagged_when_move_has_no_sources(self):
        plan = _make_plan()
        items = _make_items()

        client, _ = _make_client(
            lambda prompt, _payload: "First unsupported claim. Second unsupported claim."
        )
        # High min_source_score yields 0 selected sources for every move.
        sec = generate_section(
            plan,
            heading="Results",
            items=items,
            client=client,
            sampling=_SAMPLING,
            min_source_score=0.99,
        )
        for move in sec.moves:
            self.assertEqual(move.source_ids, ())
            self.assertEqual(len(move.grounding.sentences), 2)
            self.assertEqual(move.grounding.flagged_count, 2)
            self.assertTrue(all(s.flagged and s.reason == "unlinked" for s in move.grounding.sentences))

        # With is_claim filtering, non-claim sentences are not flagged.
        sec_non_claim = generate_section(
            plan,
            heading="Results",
            items=items,
            client=client,
            sampling=_SAMPLING,
            min_source_score=0.99,
            is_claim=lambda sentence: "First" in sentence,
        )
        self.assertEqual(sec_non_claim.moves[0].grounding.flagged_count, 1)
        self.assertTrue(sec_non_claim.moves[0].grounding.sentences[0].flagged)
        self.assertFalse(sec_non_claim.moves[0].grounding.sentences[1].flagged)

    def test_quantity_mismatch_surfaced_in_assembled_draft(self):
        plan = _make_plan()
        items = _make_items()
        client, _ = _make_client(
            lambda prompt, _payload: (
                "Scope covers sector A."
                if "Target move: scope" in prompt
                else "Crack width measured 99.0 mm in beam B1."
            )
        )
        draft = generate_draft(
            [plan],
            headings=["Results"],
            items=items,
            client=client,
            sampling=_SAMPLING,
        )
        assert draft.assembled.quantity_checks is not None
        finding_check = draft.assembled.quantity_checks[1]
        self.assertEqual(len(finding_check.unmatched), 1)
        self.assertEqual(finding_check.unmatched[0].value, 99.0)
        self.assertEqual(finding_check.unmatched[0].unit, "mm")

    def test_insufficient_support_skips_llm_and_all_unsupported_raises(self):
        unsupported = _make_unsupported_plan()
        supported = _make_plan()
        items = _make_items()
        client, transport = _make_client(lambda _p, _pl: "Generated text.")

        sec = generate_section(
            unsupported,
            heading="Appendix",
            items=items,
            client=client,
            sampling=_SAMPLING,
        )
        self.assertTrue(sec.insufficient_support)
        self.assertEqual(sec.moves, ())
        self.assertEqual(sec.selection_report.moves, ())
        self.assertEqual(sec.selection_report.unused_ids, ("src-scope", "src-finding"))
        self.assertEqual(len(transport.prompts), 0)

        # Mixed supported + unsupported succeeds; unsupported section makes 0 LLM calls.
        draft = generate_draft(
            [supported, unsupported],
            headings=["Results", "Appendix"],
            items=items,
            client=client,
            sampling=_SAMPLING,
        )
        self.assertEqual(len(transport.prompts), 2)
        self.assertEqual(len(draft.sections), 2)
        self.assertTrue(draft.sections[1].insufficient_support)
        self.assertEqual(len(draft.assembled.blocks), 2)
        self.assertNotIn("## Appendix", draft.assembled.markdown)

        # All unsupported raises ValueError.
        with self.assertRaises(ValueError):
            generate_draft(
                [unsupported],
                headings=["Appendix"],
                items=items,
                client=client,
                sampling=_SAMPLING,
            )

    def test_prior_move_continuity_and_prompt_formatting(self):
        items = _make_items()
        ex = Exemplar(
            id="ex-1",
            document_id="doc-2",
            section_type="results",
            move="finding",
            text="Exemplar text here.",
        )
        prompt = render_move_prompt(
            genre="inspection",
            section_type="results",
            move="finding",
            source_items=items,
            exemplars=(ex,),
            previous_moves=(("scope", "Prior scope text."),),
        )
        for expected_fragment in (
            "inspection",
            "results",
            "finding",
            "src-finding",
            "measurement",
            "12.5 mm",
            "mm",
            "synthetic-log",
            "ex-1",
            "Exemplar text here.",
            "scope",
            "Prior scope text.",
        ):
            self.assertIn(expected_fragment, prompt)

        plan = _make_plan()
        client, transport = _make_client(
            lambda p, _pl: (
                "First move output."
                if "Target move: scope" in p
                else "Second move output."
            )
        )
        generate_section(
            plan,
            heading="Results",
            items=items,
            client=client,
            sampling=_SAMPLING,
        )
        self.assertNotIn("First move output.", transport.prompts[0])
        self.assertIn("First move output.", transport.prompts[1])

    def test_cross_level_exemplar_refusal(self):
        plan = _make_plan()
        items = _make_items()
        index = ExemplarIndex.from_passages(
            [
                IndexedPassage(
                    id="ex-block",
                    document_id="doc-other",
                    genre="inspection",
                    section_type="results",
                    move="scope",
                    level="block",
                    text="Block-level exemplar.",
                    vector=(1.0, 0.0),
                )
            ]
        )
        client, _ = _make_client(lambda _p, _pl: "Text.")
        with self.assertRaises(CrossLevelError):
            generate_section(
                plan,
                heading="Results",
                items=items,
                client=client,
                sampling=_SAMPLING,
                exemplar_index=index,
                query_vector_for_move=lambda _m: (1.0, 0.0),
                query_level="sentence",
                current_document_id="doc-current",
            )


class DraftGeneratorValidationTest(unittest.TestCase):
    def test_rejects_empty_and_heading_line_outputs(self):
        plan = _make_plan()
        items = _make_items()

        for bad_output in ("", "   \n\t ", "# Heading\nBody.", "Line one.\n## Subheading"):
            client, _ = _make_client(lambda _p, _pl, out=bad_output: out)
            with self.assertRaises(ValueError):
                generate_section(
                    plan,
                    heading="Results",
                    items=items,
                    client=client,
                    sampling=_SAMPLING,
                )

    def test_render_move_prompt_validation(self):
        items = _make_items()
        with self.assertRaises(ValueError):
            render_move_prompt(
                genre="", section_type="results", move="scope", source_items=items, exemplars=()
            )
        with self.assertRaises(ValueError):
            render_move_prompt(
                genre="inspection", section_type="  ", move="scope", source_items=items, exemplars=()
            )
        with self.assertRaises(ValueError):
            render_move_prompt(
                genre="inspection", section_type="results", move="", source_items=items, exemplars=()
            )
        with self.assertRaises(TypeError):
            render_move_prompt(
                genre="inspection",
                section_type="results",
                move="scope",
                source_items="not-a-seq",  # type: ignore[arg-type]
                exemplars=(),
            )
        with self.assertRaises(TypeError):
            render_move_prompt(
                genre="inspection",
                section_type="results",
                move="scope",
                source_items=("bad",),  # type: ignore[arg-type]
                exemplars=(),
            )
        with self.assertRaises(TypeError):
            render_move_prompt(
                genre="inspection",
                section_type="results",
                move="scope",
                source_items=items,
                exemplars=("bad",),  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            render_move_prompt(
                genre="inspection",
                section_type="results",
                move="scope",
                source_items=items,
                exemplars=(),
                previous_moves=(("scope", ""),),
            )
        with self.assertRaises(ValueError):
            render_move_prompt(
                genre="inspection",
                section_type="results",
                move="scope",
                source_items=items,
                exemplars=(),
                previous_moves=(("only-one",),),  # type: ignore[arg-type]
            )

    def test_generate_section_validation_refusals(self):
        plan = _make_plan()
        items = _make_items()
        index = _make_exemplar_index()
        client, _ = _make_client(lambda _p, _pl: "Valid text.")

        with self.assertRaises(TypeError):
            generate_section("not-a-plan", heading="H", items=items, client=client, sampling=_SAMPLING)  # type: ignore[arg-type]
        for bad_heading in ("", "   ", "Line1\nLine2", "Line1\rLine2", 123):
            with self.assertRaises(ValueError):
                generate_section(
                    plan,
                    heading=bad_heading,  # type: ignore[arg-type]
                    items=items,
                    client=client,
                    sampling=_SAMPLING,
                )
        with self.assertRaises(TypeError):
            generate_section(plan, heading="H", items="not-seq", client=client, sampling=_SAMPLING)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            generate_section(
                plan,
                heading="H",
                items=(items[0], items[0]),
                client=client,
                sampling=_SAMPLING,
            )
        with self.assertRaises(TypeError):
            generate_section(plan, heading="H", items=items, client="not-client", sampling=_SAMPLING)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            generate_section(plan, heading="H", items=items, client=client, sampling="not-sampling")  # type: ignore[arg-type]

        # Bool and out-of-range integer rejections
        for bad_k in (True, False, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                generate_section(
                    plan, heading="H", items=items, client=client, sampling=_SAMPLING, k_sources=bad_k  # type: ignore[arg-type]
                )
        for bad_lim in (True, False, -1, 1.5):
            with self.assertRaises(ValueError):
                generate_section(
                    plan,
                    heading="H",
                    items=items,
                    client=client,
                    sampling=_SAMPLING,
                    exemplar_limit=bad_lim,  # type: ignore[arg-type]
                )
        for bad_max_doc in (True, False, 0, -2, 1.5):
            with self.assertRaises(ValueError):
                generate_section(
                    plan,
                    heading="H",
                    items=items,
                    client=client,
                    sampling=_SAMPLING,
                    max_exemplars_per_document=bad_max_doc,  # type: ignore[arg-type]
                )
        for bad_min_score in (True, math.nan, math.inf):
            with self.assertRaises(ValueError):
                generate_section(
                    plan,
                    heading="H",
                    items=items,
                    client=client,
                    sampling=_SAMPLING,
                    min_source_score=bad_min_score,  # type: ignore[arg-type]
                )

        # ExemplarIndex companion requirements
        with self.assertRaises(TypeError):
            generate_section(
                plan,
                heading="H",
                items=items,
                client=client,
                sampling=_SAMPLING,
                exemplar_index="not-an-index",  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            generate_section(
                plan,
                heading="H",
                items=items,
                client=client,
                sampling=_SAMPLING,
                exemplar_index=index,
                query_vector_for_move=None,
                current_document_id="doc-current",
            )
        with self.assertRaises(ValueError):
            generate_section(
                plan,
                heading="H",
                items=items,
                client=client,
                sampling=_SAMPLING,
                exemplar_index=index,
                query_vector_for_move=lambda _m: (1.0, 0.0),
                current_document_id=None,
            )
        with self.assertRaises(ValueError):
            generate_section(
                plan,
                heading="H",
                items=items,
                client=client,
                sampling=_SAMPLING,
                exemplar_index=index,
                query_vector_for_move=lambda _m: (1.0, 0.0),
                current_document_id="   ",
            )

    def test_generate_draft_validation_refusals(self):
        plan_a = _make_plan(genre="inspection", section_type="results")
        plan_b = _make_plan(genre="audit", section_type="methods")
        items = _make_items()
        client, _ = _make_client(lambda _p, _pl: "Valid text.")

        with self.assertRaises(TypeError):
            generate_draft("not-a-seq", items=items, client=client, sampling=_SAMPLING)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            generate_draft([], items=items, client=client, sampling=_SAMPLING)
        with self.assertRaises(TypeError):
            generate_draft(["not-a-plan"], items=items, client=client, sampling=_SAMPLING)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            generate_draft([plan_a, plan_b], items=items, client=client, sampling=_SAMPLING)
        with self.assertRaises(ValueError):
            generate_draft(
                [plan_a], headings=["A", "B"], items=items, client=client, sampling=_SAMPLING
            )
        with self.assertRaises(TypeError):
            generate_draft(
                [plan_a], headings="Results", items=items, client=client, sampling=_SAMPLING  # type: ignore[arg-type]
            )

    def test_coverage_penalty_threaded_and_validated(self):
        plan = _make_plan()
        items = (
            SourceItem(id="s1", type="observation", content="Item one.", units=(), provenance=_PROV),
            SourceItem(id="s2", type="observation", content="Item two.", units=(), provenance=_PROV),
            SourceItem(id="s3", type="observation", content="Item three.", units=(), provenance=_PROV),
        )
        # Constant score so without penalty both moves pick ("s1",); with penalty=0.5
        # move 1 picks ("s1",) and move 2 picks ("s2",).
        client_indep, _ = _make_client(lambda _p, _pl: "Grounded statement.")
        draft_indep = generate_draft(
            [plan],
            headings=["Results"],
            items=items,
            client=client_indep,
            sampling=_SAMPLING,
            score=lambda _q, _it: 0.9,
            k_sources=1,
            coverage_penalty=0.0,
        )
        self.assertEqual(draft_indep.sections[0].moves[0].source_ids, ("s1",))
        self.assertEqual(draft_indep.sections[0].moves[1].source_ids, ("s1",))
        self.assertEqual(draft_indep.assembled.status, "draft")
        self.assertTrue(all(b.provenance == "machine" for b in draft_indep.assembled.blocks))

        client_cov, _ = _make_client(lambda _p, _pl: "Grounded statement.")
        draft_cov = generate_draft(
            [plan],
            headings=["Results"],
            items=items,
            client=client_cov,
            sampling=_SAMPLING,
            score=lambda _q, _it: 0.9,
            k_sources=1,
            coverage_penalty=0.5,
        )
        self.assertEqual(draft_cov.sections[0].moves[0].source_ids, ("s1",))
        self.assertEqual(draft_cov.sections[0].moves[1].source_ids, ("s2",))
        self.assertEqual(draft_cov.sections[0].selection_report.unused_ids, ("s3",))
        self.assertEqual(draft_cov.assembled.status, "draft")
        self.assertTrue(all(b.provenance == "machine" for b in draft_cov.assembled.blocks))

        # Reject bool, negative, NaN, Inf coverage_penalty
        client_bad, _ = _make_client(lambda _p, _pl: "Grounded statement.")
        for bad_pen in (True, False, -0.1, math.nan, math.inf, -math.inf):
            with self.assertRaises((ValueError, TypeError)):
                generate_section(
                    plan,
                    heading="Results",
                    items=items,
                    client=client_bad,
                    sampling=_SAMPLING,
                    coverage_penalty=bad_pen,  # type: ignore[arg-type]
                )


if __name__ == "__main__":
    unittest.main()
