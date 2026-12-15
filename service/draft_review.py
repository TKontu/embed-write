"""Stage 2 draft review flow and editor handoff library (todo-07 AD-08).

Architecture §5.11: opens a generated Stage 2 draft with overlays enabled and
the open-issues list deterministically sorted by severity (``high`` ->
``medium`` -> ``low``), tracks per-issue resolution without mutating the draft,
and delegates final status promotion solely to ``service.draft_status.mark_reviewed``
(invariant I5) while computing per-move edit rates via
``service.correction_metrics.correction_metrics`` (AD-10).

Pure stdlib plus internal modules, deterministic, local only (I9). Ordinal
severity labels only; no combined quality metric is computed (I8).

Unwired in live UI/editor by design until gates G-02 / G-05 pass and editor
shell wiring lands (I6). Memory is O(blocks + sentences + issues).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
from dataclasses import dataclass

from service.correction_metrics import DraftCorrection, correction_metrics
from service.draft_assembly import AssembledDraft
from service.draft_generator import GeneratedDraft
from service.draft_status import DRAFT, ReviewAction, mark_reviewed

__all__ = [
    "CompletedDraftReview",
    "DraftIssue",
    "DraftReviewSession",
    "OverlayState",
    "SEVERITY_HIGH",
    "SEVERITY_LOW",
    "SEVERITY_MEDIUM",
    "SEVERITY_ORDER",
    "complete_review",
    "open_draft_review",
    "resolve_issue",
    "to_editor_payload",
]

SEVERITY_HIGH = "high"
SEVERITY_MEDIUM = "medium"
SEVERITY_LOW = "low"
SEVERITY_ORDER: tuple[str, ...] = (SEVERITY_HIGH, SEVERITY_MEDIUM, SEVERITY_LOW)

_SEVERITY_RANK: dict[str, int] = {
    label: rank for rank, label in enumerate(SEVERITY_ORDER)
}
_DEFAULT_SIGNALS: tuple[str, ...] = ("moves", "grounding", "quantities")


@dataclass(frozen=True)
class DraftIssue:
    issue_id: str
    severity: str
    kind: str
    section: str
    block_index: int | None
    move: str | None
    sentence_index: int | None
    text: str
    detail: str
    resolved: bool = False


@dataclass(frozen=True)
class OverlayState:
    enabled: bool = True
    active_signals: tuple[str, ...] = _DEFAULT_SIGNALS
    show_provenance: bool = True


def _issue_sort_key(issue: DraftIssue) -> tuple[int, int, int, str, str]:
    severity_rank = _SEVERITY_RANK.get(issue.severity, len(SEVERITY_ORDER))
    block_order = issue.block_index if issue.block_index is not None else -1
    sentence_order = issue.sentence_index if issue.sentence_index is not None else -1
    return (severity_rank, block_order, sentence_order, issue.kind, issue.issue_id)


@dataclass(frozen=True)
class DraftReviewSession:
    draft: GeneratedDraft
    assembled: AssembledDraft
    overlays: OverlayState
    issues: tuple[DraftIssue, ...]

    @property
    def open_issues(self) -> tuple[DraftIssue, ...]:
        return tuple(
            sorted(
                (issue for issue in self.issues if not issue.resolved),
                key=_issue_sort_key,
            )
        )


@dataclass(frozen=True)
class CompletedDraftReview:
    assembled: AssembledDraft
    correction: DraftCorrection | None
    unresolved_issues: tuple[DraftIssue, ...]
    overlays: OverlayState


def _require_sequence(name: str, value: object) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence, got {type(value).__name__}")
    return value


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty str")
    return value.strip()


def _raw_issue_sort_key(
    item: tuple[str, str, str, int | None, str | None, int | None, str, str],
) -> tuple[int, int, int, str, str, str, str, str]:
    severity, kind, section, block_index, move, sentence_index, text, detail = item
    severity_rank = _SEVERITY_RANK.get(severity, len(SEVERITY_ORDER))
    block_order = block_index if block_index is not None else -1
    sentence_order = sentence_index if sentence_index is not None else -1
    return (
        severity_rank,
        block_order,
        sentence_order,
        kind,
        section,
        move or "",
        text,
        detail,
    )


def open_draft_review(
    draft: GeneratedDraft,
    *,
    extra_signals: Sequence[str] = (),
) -> DraftReviewSession:
    """Open a Stage 2 draft for expert review with overlays on and sorted issues."""
    if not isinstance(draft, GeneratedDraft):
        raise TypeError(f"draft must be GeneratedDraft, got {type(draft).__name__}")
    if not isinstance(draft.assembled, AssembledDraft):
        raise TypeError(
            f"draft.assembled must be AssembledDraft, got {type(draft.assembled).__name__}"
        )
    if draft.assembled.status != DRAFT:
        raise ValueError(
            f"draft status is {draft.assembled.status!r}, expected {DRAFT!r}"
        )

    extra_seq = _require_sequence("extra_signals", extra_signals)
    cleaned_extra = tuple(
        _require_non_empty_str("extra_signals element", item) for item in extra_seq
    )
    active_signals = tuple(dict.fromkeys((*_DEFAULT_SIGNALS, *cleaned_extra)))
    overlays = OverlayState(
        enabled=True,
        active_signals=active_signals,
        show_provenance=True,
    )

    total_moves = sum(len(sec.moves) for sec in draft.sections)
    if total_moves != len(draft.assembled.blocks):
        raise ValueError(
            f"draft move count ({total_moves}) does not match assembled block count "
            f"({len(draft.assembled.blocks)})"
        )
    qchecks = draft.assembled.quantity_checks
    if qchecks is not None and len(qchecks) != len(draft.assembled.blocks):
        raise ValueError(
            f"quantity_checks length ({len(qchecks)}) does not match block count "
            f"({len(draft.assembled.blocks)})"
        )

    # Raw tuples: (severity, kind, section, block_index, move, sentence_index, text, detail)
    raw_issues: list[
        tuple[str, str, str, int | None, str | None, int | None, str, str]
    ] = []

    block_idx = 0
    for sec in draft.sections:
        if sec.insufficient_support:
            raw_issues.append(
                (
                    SEVERITY_MEDIUM,
                    "insufficient-support",
                    sec.heading,
                    None,
                    None,
                    None,
                    sec.heading,
                    f"Section {sec.heading!r} ({sec.section_type}) has insufficient corpus support.",
                )
            )
        for move in sec.moves:
            for sg in move.grounding.sentences:
                if sg.flagged:
                    if sg.reason == "unknown-source":
                        detail = (
                            "Claim references unknown source id(s): "
                            f"{', '.join(sg.unknown_ids)}."
                        )
                        kind = "unknown-source"
                    elif sg.reason == "unlinked":
                        detail = "Claim has no linked source items."
                        kind = "unlinked"
                    else:
                        kind = sg.reason or "unlinked"
                        detail = f"Claim flagged by grounding check ({kind})."
                    raw_issues.append(
                        (
                            SEVERITY_HIGH,
                            kind,
                            sec.heading,
                            block_idx,
                            move.move,
                            sg.index,
                            sg.text,
                            detail,
                        )
                    )
                elif sg.unknown_ids:
                    raw_issues.append(
                        (
                            SEVERITY_MEDIUM,
                            "partial-unknown-source",
                            sec.heading,
                            block_idx,
                            move.move,
                            sg.index,
                            sg.text,
                            "Sentence links known source(s) but also references unknown "
                            f"source id(s): {', '.join(sg.unknown_ids)}.",
                        )
                    )

            if qchecks is not None:
                for qty in qchecks[block_idx].unmatched:
                    unit_label = qty.unit if qty.unit is not None else "none"
                    raw_issues.append(
                        (
                            SEVERITY_HIGH,
                            "unmatched-quantity",
                            sec.heading,
                            block_idx,
                            move.move,
                            None,
                            qty.text,
                            f"Unmatched quantity {qty.text!r} "
                            f"(unit={unit_label}, span={qty.span[0]}..{qty.span[1]}).",
                        )
                    )

            block_idx += 1

    if qchecks is None:
        raw_issues.append(
            (
                SEVERITY_LOW,
                "no-quantity-check",
                "",
                None,
                None,
                None,
                "",
                "Quantity check was not run during draft assembly.",
            )
        )

    raw_issues.sort(key=_raw_issue_sort_key)
    issues = tuple(
        DraftIssue(
            issue_id=f"issue-{idx:04d}",
            severity=severity,
            kind=kind,
            section=section,
            block_index=b_idx,
            move=move_name,
            sentence_index=s_idx,
            text=text,
            detail=detail,
            resolved=False,
        )
        for idx, (
            severity,
            kind,
            section,
            b_idx,
            move_name,
            s_idx,
            text,
            detail,
        ) in enumerate(raw_issues, start=1)
    )
    return DraftReviewSession(
        draft=draft,
        assembled=draft.assembled,
        overlays=overlays,
        issues=issues,
    )


def resolve_issue(session: DraftReviewSession, issue_id: str) -> DraftReviewSession:
    """Return a new session with ``issue_id`` marked resolved (never mutates input)."""
    if not isinstance(session, DraftReviewSession):
        raise TypeError(
            f"session must be DraftReviewSession, got {type(session).__name__}"
        )
    target_id = _require_non_empty_str("issue_id", issue_id)

    found = False
    updated: list[DraftIssue] = []
    for issue in session.issues:
        if issue.issue_id == target_id:
            found = True
            if issue.resolved:
                raise ValueError(f"issue {target_id!r} is already resolved")
            updated.append(dataclasses.replace(issue, resolved=True))
        else:
            updated.append(issue)

    if not found:
        raise KeyError(f"unknown issue_id: {target_id!r}")

    return dataclasses.replace(session, issues=tuple(updated))


def complete_review(
    session: DraftReviewSession,
    action: ReviewAction,
    *,
    final_texts: Sequence[str] | None = None,
    require_no_high_issues: bool = True,
) -> CompletedDraftReview:
    """Complete expert review, compute optional correction metrics, and promote via AD-07."""
    if not isinstance(session, DraftReviewSession):
        raise TypeError(
            f"session must be DraftReviewSession, got {type(session).__name__}"
        )
    if not isinstance(action, ReviewAction):
        raise TypeError(f"action must be ReviewAction, got {type(action).__name__}")
    if not isinstance(require_no_high_issues, bool):
        raise TypeError(
            f"require_no_high_issues must be bool, got {type(require_no_high_issues).__name__}"
        )

    open_issues = session.open_issues
    if require_no_high_issues:
        unresolved_high = [
            issue.issue_id
            for issue in open_issues
            if issue.severity == SEVERITY_HIGH
        ]
        if unresolved_high:
            raise ValueError(
                "cannot complete review with unresolved high-severity issue(s): "
                + ", ".join(unresolved_high)
            )

    correction: DraftCorrection | None = None
    if final_texts is not None:
        text_seq = _require_sequence("final_texts", final_texts)
        validated_texts: list[str] = []
        for idx, item in enumerate(text_seq):
            if not isinstance(item, str):
                raise TypeError(
                    f"final_texts[{idx}] must be str, got {type(item).__name__}"
                )
            validated_texts.append(item)
        correction = correction_metrics(session.assembled.blocks, validated_texts)

    promoted = mark_reviewed(session.assembled, action)
    return CompletedDraftReview(
        assembled=promoted,
        correction=correction,
        unresolved_issues=open_issues,
        overlays=session.overlays,
    )


def to_editor_payload(session: DraftReviewSession) -> dict[str, object]:
    """Serialize a review session into a deterministic JSON-ready editor payload."""
    if not isinstance(session, DraftReviewSession):
        raise TypeError(
            f"session must be DraftReviewSession, got {type(session).__name__}"
        )
    return {
        "genre": session.draft.genre,
        "status": session.assembled.status,
        "markdown": session.assembled.markdown,
        "overlays": {
            "enabled": session.overlays.enabled,
            "active_signals": list(session.overlays.active_signals),
            "show_provenance": session.overlays.show_provenance,
        },
        "blocks": [
            {
                "index": idx,
                "section": block.section,
                "move": block.move,
                "text": block.text,
                "provenance": block.provenance,
            }
            for idx, block in enumerate(session.assembled.blocks)
        ],
        "open_issues": [
            {
                "issue_id": issue.issue_id,
                "severity": issue.severity,
                "kind": issue.kind,
                "section": issue.section,
                "block_index": issue.block_index,
                "move": issue.move,
                "sentence_index": issue.sentence_index,
                "text": issue.text,
                "detail": issue.detail,
                "resolved": issue.resolved,
            }
            for issue in session.open_issues
        ],
    }
