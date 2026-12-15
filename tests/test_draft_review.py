"""Unit tests for AD-08 draft review flow (service.draft_review).

All data is synthetic and offline; uses deterministic in-memory fixtures and
a fake LLMClient transport with zero network calls.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import io
import json
import unittest

from analysis.expected_moves import ExpectedMoves
from analysis.transitions import LabelledSection, TransitionStats
from generation.llm_client import LLMClient
from generation.run_record import GenerationRunRecord, SamplingParams
from service.correction_metrics import DraftCorrection
from service.draft_assembly import AssembledDraft, assemble_draft
from service.draft_generator import (
    GeneratedDraft,
    GeneratedMove,
    GeneratedSection,
    generate_draft,
)
from service.draft_planner import SectionPlan, plan_section
from service.draft_review import (
    SEVERITY_HIGH,
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    SEVERITY_ORDER,
    CompletedDraftReview,
    DraftIssue,
    DraftReviewSession,
    OverlayState,
    complete_review,
    open_draft_review,
    resolve_issue,
    to_editor_payload,
)
from service.draft_status import DRAFT, REVIEWED, ReviewAction, mark_reviewed
from service.grounding_check import GeneratedSentence, check_grounding
from service.source_items import Provenance, SourceItem
from service.source_selection import SelectionReport

_PROV = Provenance(
    source="synthetic-log",
    locator="row-1",
    recorded_by="test",
    recorded_at=None,
)

_SAMPLING = SamplingParams(seed=7, temperature=0.0, top_p=1.0, max_tokens=128)


class _FakeTransport:
    """Deterministic offline transport for LLMClient."""

    def __init__(self, responder):
        self._responder = responder

    def __call__(self, request):
        payload = json.loads(request.data.decode("utf-8"))
        prompt = payload["messages"][0]["content"]
        content = self._responder(prompt)
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        return io.BytesIO(body)


def _make_client(responder) -> LLMClient:
    return LLMClient(
        "http://127.0.0.1:8000/v1",
        "synthetic-local-7b",
        transport=_FakeTransport(responder),
    )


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


def _make_run_record(text: str) -> GenerationRunRecord:
    return GenerationRunRecord.build(
        prompt="synthetic-prompt",
        exemplar_ids=(),
        model="synthetic-local-7b",
        sampling=(_SAMPLING,),
        candidates=(text,),
    )


def _make_rich_issue_draft(*, with_quantity_checks: bool = True) -> GeneratedDraft:
    """Construct a synthetic GeneratedDraft exercising every issue kind."""
    items = _make_items()
    empty_sel = SelectionReport(moves=(), unused_ids=())

    # Block 0: partial-unknown-source (medium) + unknown-source (high) + unmatched quantity 99 kg (high)
    text_0 = "First sentence has partial unknown source. Second sentence is unsupported at 99 kg."
    grounding_0 = check_grounding(
        (
            GeneratedSentence("First sentence has partial unknown source.", ("src-scope", "ghost-1")),
            GeneratedSentence("Second sentence is unsupported at 99 kg.", ("ghost-2",)),
        ),
        items,
    )
    move_0 = GeneratedMove(
        section_type="results",
        move="scope",
        text=text_0,
        source_ids=("src-scope",),
        exemplar_ids=(),
        run_record=_make_run_record(text_0),
        grounding=grounding_0,
    )

    # Block 1: unlinked (high)
    text_1 = "Unlinked claim with no source identifiers."
    grounding_1 = check_grounding(
        (GeneratedSentence(text_1, ()),),
        items,
    )
    move_1 = GeneratedMove(
        section_type="results",
        move="finding",
        text=text_1,
        source_ids=(),
        exemplar_ids=(),
        run_record=_make_run_record(text_1),
        grounding=grounding_1,
    )

    sec_results = GeneratedSection(
        heading="Results",
        section_type="results",
        moves=(move_0, move_1),
        selection_report=empty_sel,
        insufficient_support=False,
    )
    sec_appendix = GeneratedSection(
        heading="Appendix",
        section_type="appendix",
        moves=(),
        selection_report=empty_sel,
        insufficient_support=True,
    )

    assembled = assemble_draft(
        [("Results", [("scope", text_0), ("finding", text_1)])],
        items=items if with_quantity_checks else None,
    )
    return GeneratedDraft(
        genre="inspection",
        sections=(sec_results, sec_appendix),
        assembled=assembled,
        run_records=(move_0.run_record, move_1.run_record),
        grounding_reports=(grounding_0, grounding_1),
        total_flagged_sentences=grounding_0.flagged_count + grounding_1.flagged_count,
    )


class DraftReviewTest(unittest.TestCase):
    def test_severity_constants(self):
        self.assertEqual(SEVERITY_HIGH, "high")
        self.assertEqual(SEVERITY_MEDIUM, "medium")
        self.assertEqual(SEVERITY_LOW, "low")
        self.assertEqual(SEVERITY_ORDER, ("high", "medium", "low"))

    def test_open_draft_review_from_generate_draft_enables_overlays_and_sorts_issues(self):
        def responder(prompt: str) -> str:
            if "Target move: scope" in prompt:
                return "Scope covers concrete beam inspection in sector A."
            return "Finding reports 42.0 kg load not present in sources."

        draft = generate_draft(
            [_make_plan(), _make_unsupported_plan()],
            headings=["Results", "Appendix"],
            items=_make_items(),
            client=_make_client(responder),
            sampling=_SAMPLING,
        )
        session = open_draft_review(draft, extra_signals=("register", "grounding", "  moves "))
        self.assertIsInstance(session, DraftReviewSession)
        self.assertIsInstance(session.overlays, OverlayState)
        self.assertTrue(session.overlays.enabled)
        self.assertTrue(session.overlays.show_provenance)
        self.assertEqual(
            session.overlays.active_signals,
            ("moves", "grounding", "quantities", "register"),
        )
        self.assertEqual(session.assembled.status, DRAFT)

        kinds = [issue.kind for issue in session.open_issues]
        severities = [issue.severity for issue in session.open_issues]
        self.assertEqual(kinds, ["unmatched-quantity", "insufficient-support"])
        self.assertEqual(severities, [SEVERITY_HIGH, SEVERITY_MEDIUM])

    def test_open_draft_review_collects_and_sorts_all_issue_kinds(self):
        draft_with_qc = _make_rich_issue_draft(with_quantity_checks=True)
        session = open_draft_review(draft_with_qc)
        self.assertTrue(session.overlays.enabled)

        open_issues = session.open_issues
        severities = [i.severity for i in open_issues]
        rank = {s: idx for idx, s in enumerate(SEVERITY_ORDER)}
        self.assertEqual(severities, sorted(severities, key=rank.__getitem__))

        kinds = [i.kind for i in open_issues]
        self.assertIn("unknown-source", kinds)
        self.assertIn("unlinked", kinds)
        self.assertIn("unmatched-quantity", kinds)
        self.assertIn("partial-unknown-source", kinds)
        self.assertIn("insufficient-support", kinds)
        self.assertNotIn("no-quantity-check", kinds)

        # Verify exact severity classification per kind
        by_kind = {i.kind: i for i in open_issues}
        self.assertEqual(by_kind["unknown-source"].severity, SEVERITY_HIGH)
        self.assertEqual(by_kind["unlinked"].severity, SEVERITY_HIGH)
        self.assertEqual(by_kind["unmatched-quantity"].severity, SEVERITY_HIGH)
        self.assertEqual(by_kind["partial-unknown-source"].severity, SEVERITY_MEDIUM)
        self.assertEqual(by_kind["insufficient-support"].severity, SEVERITY_MEDIUM)
        self.assertIsNone(by_kind["insufficient-support"].block_index)
        self.assertIsNone(by_kind["insufficient-support"].move)
        self.assertIsNone(by_kind["insufficient-support"].sentence_index)

        # Verify exact deterministic tie-breaking order:
        # (severity_rank, block_order, sentence_order, kind, issue_id)
        self.assertEqual(
            kinds,
            [
                "unmatched-quantity",      # high, block 0, sentence None (-1)
                "unknown-source",          # high, block 0, sentence 1
                "unlinked",                # high, block 1, sentence 0
                "insufficient-support",    # medium, block None (-1), sentence None (-1)
                "partial-unknown-source",  # medium, block 0, sentence 0
            ],
        )

        # Unique deterministic issue IDs
        ids = [i.issue_id for i in open_issues]
        self.assertEqual(len(ids), len(set(ids)))
        session_again = open_draft_review(draft_with_qc)
        self.assertEqual([i.issue_id for i in session_again.open_issues], ids)

    def test_clean_draft_has_zero_open_issues_and_completes_immediately(self):
        def responder(prompt: str) -> str:
            if "Target move: scope" in prompt:
                return "Scope covers concrete beam inspection in sector A."
            return "Finding shows crack width of 12.5 mm along beam B1."

        draft = generate_draft(
            [_make_plan()],
            headings=["Results"],
            items=_make_items(),
            client=_make_client(responder),
            sampling=_SAMPLING,
        )
        session = open_draft_review(draft)
        self.assertTrue(session.overlays.enabled)
        self.assertEqual(session.open_issues, ())
        completed = complete_review(
            session, ReviewAction(user_id="expert-1", confirmed=True)
        )
        self.assertEqual(completed.assembled.status, REVIEWED)
        self.assertEqual(completed.unresolved_issues, ())
        self.assertIsNone(completed.correction)

    def test_no_quantity_check_emits_low_severity_issue_last(self):
        draft_no_qc = _make_rich_issue_draft(with_quantity_checks=False)
        session = open_draft_review(draft_no_qc)
        open_issues = session.open_issues
        self.assertEqual(open_issues[-1].kind, "no-quantity-check")
        self.assertEqual(open_issues[-1].severity, SEVERITY_LOW)
        self.assertIsNone(open_issues[-1].block_index)
        # Ensure high -> medium -> low order
        severities = [i.severity for i in open_issues]
        self.assertEqual(severities[0], SEVERITY_HIGH)
        self.assertIn(SEVERITY_MEDIUM, severities)
        self.assertEqual(severities[-1], SEVERITY_LOW)

    def test_resolve_issue_immutability_and_errors(self):
        session = open_draft_review(_make_rich_issue_draft(with_quantity_checks=False))
        target = session.open_issues[0]

        updated = resolve_issue(session, target.issue_id)
        # Original session is unchanged
        self.assertEqual(len(session.open_issues), len(session.issues))
        self.assertEqual(len(updated.open_issues), len(session.open_issues) - 1)
        self.assertNotIn(target.issue_id, [i.issue_id for i in updated.open_issues])
        self.assertEqual(updated.assembled.status, DRAFT)

        with self.assertRaises(KeyError):
            resolve_issue(updated, "nonexistent-issue-id")
        with self.assertRaises(ValueError):
            resolve_issue(updated, target.issue_id)
        with self.assertRaises(ValueError):
            resolve_issue(updated, "   ")
        with self.assertRaises(TypeError):
            resolve_issue("not-a-session", target.issue_id)

    def test_complete_review_blocks_high_issues_and_promotes_via_mark_reviewed(self):
        draft = _make_rich_issue_draft(with_quantity_checks=False)
        session = open_draft_review(draft)
        action = ReviewAction(user_id="expert-1", confirmed=True)

        # Blocked while high-severity issues remain open
        with self.assertRaises(ValueError) as ctx:
            complete_review(session, action)
        for issue in session.open_issues:
            if issue.severity == SEVERITY_HIGH:
                self.assertIn(issue.issue_id, str(ctx.exception))
        self.assertEqual(session.assembled.status, DRAFT)

        # Succeeds when require_no_high_issues=False
        forced = complete_review(session, action, require_no_high_issues=False)
        self.assertIsInstance(forced, CompletedDraftReview)
        self.assertEqual(forced.assembled.status, REVIEWED)
        self.assertEqual(session.assembled.status, DRAFT)
        self.assertIsNone(forced.correction)
        self.assertEqual(forced.unresolved_issues, session.open_issues)

        # Resolve all high-severity issues, then complete with final_texts
        resolved_session = session
        for issue in session.open_issues:
            if issue.severity == SEVERITY_HIGH:
                resolved_session = resolve_issue(resolved_session, issue.issue_id)

        final_texts = [
            "First sentence has partial unknown source. Edited second sentence.",
            "Edited unlinked claim.",
        ]
        completed = complete_review(
            resolved_session,
            action,
            final_texts=final_texts,
        )
        self.assertEqual(completed.assembled.status, REVIEWED)
        self.assertEqual(resolved_session.assembled.status, DRAFT)
        self.assertIsInstance(completed.correction, DraftCorrection)
        self.assertEqual(completed.correction.machine_sentences, 3)
        self.assertEqual(completed.correction.edited_sentences, 2)
        self.assertTrue(
            all(i.severity != SEVERITY_HIGH for i in completed.unresolved_issues)
        )

    def test_complete_review_rejects_invalid_review_action(self):
        draft = _make_rich_issue_draft(with_quantity_checks=False)
        session = open_draft_review(draft)
        for bad_action in (
            ReviewAction(user_id="expert-1", confirmed=False),
            ReviewAction(user_id="", confirmed=True),
            ReviewAction(user_id="   ", confirmed=True),
        ):
            with self.assertRaises(ValueError):
                complete_review(session, bad_action, require_no_high_issues=False)
        with self.assertRaises(TypeError):
            complete_review(session, "not-an-action", require_no_high_issues=False)
        self.assertEqual(session.assembled.status, DRAFT)

    def test_to_editor_payload_json_serializable_and_ordered(self):
        session = open_draft_review(_make_rich_issue_draft(with_quantity_checks=False))
        payload = to_editor_payload(session)
        serialized = json.dumps(payload)
        parsed = json.loads(serialized)

        self.assertEqual(parsed["genre"], "inspection")
        self.assertEqual(parsed["status"], DRAFT)
        self.assertEqual(parsed["markdown"], session.assembled.markdown)
        self.assertTrue(parsed["overlays"]["enabled"])
        self.assertTrue(parsed["overlays"]["show_provenance"])
        self.assertEqual(
            parsed["overlays"]["active_signals"],
            ["moves", "grounding", "quantities"],
        )
        self.assertEqual(len(parsed["blocks"]), 2)
        self.assertEqual(parsed["blocks"][0]["index"], 0)
        self.assertEqual(parsed["blocks"][0]["provenance"], "machine")
        self.assertEqual(
            [i["issue_id"] for i in parsed["open_issues"]],
            [i.issue_id for i in session.open_issues],
        )
        # No aggregate/combined score key (I8)
        self.assertNotIn("score", parsed)
        self.assertNotIn("overall_score", parsed)
        self.assertNotIn("combined_score", parsed)

    def test_input_validation_and_immutability(self):
        draft = _make_rich_issue_draft(with_quantity_checks=False)

        with self.assertRaises(TypeError):
            open_draft_review("not-a-draft")
        with self.assertRaises(TypeError):
            open_draft_review(draft, extra_signals="register")
        with self.assertRaises(ValueError):
            open_draft_review(draft, extra_signals=("",))

        # Already-reviewed draft must be refused by open_draft_review (I5)
        reviewed_assembled = mark_reviewed(
            draft.assembled, ReviewAction(user_id="expert-1", confirmed=True)
        )
        reviewed_draft = GeneratedDraft(
            genre=draft.genre,
            sections=draft.sections,
            assembled=reviewed_assembled,
            run_records=draft.run_records,
            grounding_reports=draft.grounding_reports,
            total_flagged_sentences=draft.total_flagged_sentences,
        )
        with self.assertRaises(ValueError):
            open_draft_review(reviewed_draft)

        session = open_draft_review(draft)
        action = ReviewAction(user_id="expert-1", confirmed=True)
        with self.assertRaises(TypeError):
            complete_review("not-a-session", action)
        with self.assertRaises(TypeError):
            complete_review(session, action, require_no_high_issues=1)
        with self.assertRaises(TypeError):
            complete_review(
                session, action, final_texts="not-a-seq", require_no_high_issues=False
            )
        with self.assertRaises(TypeError):
            complete_review(
                session, action, final_texts=[123, "ok"], require_no_high_issues=False
            )
        with self.assertRaises(ValueError):
            complete_review(
                session, action, final_texts=["only-one"], require_no_high_issues=False
            )
        with self.assertRaises(TypeError):
            to_editor_payload("not-a-session")

        # Frozen dataclasses
        with self.assertRaises(FrozenInstanceError):
            session.overlays = OverlayState(enabled=False)
        with self.assertRaises(FrozenInstanceError):
            session.issues[0].resolved = True


if __name__ == "__main__":
    unittest.main()
