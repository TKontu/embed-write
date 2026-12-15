"""Critic rerank for generation (VF-09).

Deterministic, stdlib-only default ordering of filtered proposal candidates by
``Move preserved`` and ``Register fit`` axes, strictly subject to the VF-08
meaning-preservation filter (:mod:`service.proposal_filter`).

Invariants enforced:

- **I5 (expert decides):** the ordering is a default presentation order
  (``ordering_kind == "default"``), never a verdict or auto-apply; hidden
  candidates remain hidden and viewable on request via ``hidden`` or
  ``all_candidates(include_hidden=True)``, and are never promoted into
  ``visible``.
- **I6 (gated capabilities default off):** delegates filtering to
  :func:`service.proposal_filter.filter_proposal` (G-08 default off until
  ``experiments/results/G-08.md`` reads ``passed``).
- **I8 (no aggregate score):** strictly lexicographic ordering across separate
  axes; zero weighted sums, composites, or combined scores (VF-10).
- **I9 (local-only):** pure stdlib plus local modules, zero network calls.

Unwired in live proposal UI by design until UX-01/UX-02 UI wiring and gates
G-02/G-06/G-08 pass. Single-proposal ``O(n log n)`` sort and ``O(n)`` memory
bounded by the proposal's candidate count (no corpus loops).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from analysis.signal_gates import DEFAULT_RESULTS_DIR
from generation.propose import Proposal
from service.proposal_filter import (
    FilteredCandidate,
    FilteredProposal,
    filter_proposal,
)
from service.verify_panel import VerificationPanel

ORDERING_KIND = "default"
ORDERING_NOTE = "default ordering by move and register fit; not a verdict (I5/I8)"
MOVE_AXIS = "Move preserved"
REGISTER_AXIS = "Register fit"
RERANK_CRITERIA: tuple[str, ...] = ("move_preserved", "register_fit")


def _finite_float(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val):
        return None
    return val


def _unit_interval_float(raw: object) -> float | None:
    val = _finite_float(raw)
    if val is None or val < 0.0 or val > 1.0:
        return None
    return val


def _nonneg_finite_float(raw: object) -> float | None:
    val = _finite_float(raw)
    if val is None or val < 0.0:
        return None
    return val


@dataclass(frozen=True)
class RankedCandidate:
    """One visible candidate with its 1-based default rank and separate axis values."""

    candidate: FilteredCandidate
    rank: int
    move_preserved: bool | None
    move_confidence: float | None
    register_distance: float | None
    register_improvement: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "candidate": self.candidate.to_dict(),
            "move_preserved": self.move_preserved,
            "move_confidence": self.move_confidence,
            "register_distance": self.register_distance,
            "register_improvement": self.register_improvement,
        }


@dataclass(frozen=True)
class RerankedProposal:
    """Filtered proposal whose visible candidates are in default reranked order."""

    visible: tuple[RankedCandidate, ...]
    hidden: tuple[FilteredCandidate, ...]
    hidden_count: int
    gate_active: bool
    threshold: float
    ordering_kind: str = ORDERING_KIND
    criteria: tuple[str, ...] = RERANK_CRITERIA
    note: str = ORDERING_NOTE

    @property
    def total_count(self) -> int:
        return len(self.visible) + len(self.hidden)

    def all_candidates(self, include_hidden: bool = False) -> tuple[FilteredCandidate, ...]:
        """Return visible candidates in default order, optionally followed by hidden in original index order."""
        visible_cands = tuple(item.candidate for item in self.visible)
        if not include_hidden:
            return visible_cands
        hidden_ordered = tuple(sorted(self.hidden, key=lambda item: item.index))
        return visible_cands + hidden_ordered

    def to_dict(self, include_hidden: bool = False) -> dict[str, object]:
        payload: dict[str, object] = {
            "ordering_kind": self.ordering_kind,
            "criteria": list(self.criteria),
            "note": self.note,
            "visible": [item.to_dict() for item in self.visible],
            "hidden_count": self.hidden_count,
            "total_count": self.total_count,
            "gate_active": self.gate_active,
            "threshold": self.threshold,
        }
        if include_hidden:
            payload["hidden"] = [item.to_dict() for item in self.hidden]
        return payload


def extract_move_fit(panel: VerificationPanel) -> tuple[bool | None, float | None]:
    """Extract ``(preserved, confidence)`` from a panel's ``Move preserved`` axis."""
    if not isinstance(panel, VerificationPanel):
        raise TypeError(f"panel must be VerificationPanel, got {type(panel).__name__}")
    try:
        entry = panel.entry(MOVE_AXIS)
    except KeyError:
        return (None, None)
    if entry.status != "ok" or not isinstance(entry.value, dict):
        return (None, None)
    value = entry.value
    raw_preserved = value.get("preserved")
    preserved = raw_preserved if isinstance(raw_preserved, bool) else None
    confidence = _unit_interval_float(value.get("confidence"))
    return (preserved, confidence)


def extract_register_fit(panel: VerificationPanel) -> tuple[float | None, float | None]:
    """Extract ``(distance, improvement)`` from a panel's ``Register fit`` axis."""
    if not isinstance(panel, VerificationPanel):
        raise TypeError(f"panel must be VerificationPanel, got {type(panel).__name__}")
    try:
        entry = panel.entry(REGISTER_AXIS)
    except KeyError:
        return (None, None)
    if entry.status != "ok" or not isinstance(entry.value, dict):
        return (None, None)
    value = entry.value
    raw_dist = value["distance_after"] if "distance_after" in value else value.get("distance")
    distance = _nonneg_finite_float(raw_dist)

    dist_before = _nonneg_finite_float(value.get("distance_before"))
    dist_after = _nonneg_finite_float(value.get("distance_after"))
    if dist_before is not None and dist_after is not None:
        diff = dist_before - dist_after
        improvement: float | None = diff if math.isfinite(diff) else None
    else:
        improvement = _finite_float(value.get("improvement"))
    return (distance, improvement)


def _sort_key(
    candidate: FilteredCandidate,
    move_preserved: bool | None,
    move_confidence: float | None,
    register_distance: float | None,
    register_improvement: float | None,
) -> tuple[int, tuple[int, float], tuple[int, float], tuple[int, float], int]:
    if move_preserved is True:
        move_tier = 0
    elif move_preserved is None:
        move_tier = 1
    else:
        move_tier = 2

    conf_key = (0, -move_confidence) if move_confidence is not None else (1, 0.0)
    dist_key = (0, register_distance) if register_distance is not None else (1, 0.0)
    impr_key = (0, -register_improvement) if register_improvement is not None else (1, 0.0)
    return (move_tier, conf_key, dist_key, impr_key, candidate.index)


def rerank_filtered(filtered: FilteredProposal) -> RerankedProposal:
    """Order ``filtered.visible`` lexicographically by move and register fit; keep ``hidden`` intact."""
    if not isinstance(filtered, FilteredProposal):
        raise TypeError(f"filtered must be FilteredProposal, got {type(filtered).__name__}")

    extracted: list[
        tuple[
            tuple[int, tuple[int, float], tuple[int, float], tuple[int, float], int],
            FilteredCandidate,
            bool | None,
            float | None,
            float | None,
            float | None,
        ]
    ] = []
    for candidate in filtered.visible:
        move_preserved, move_confidence = extract_move_fit(candidate.panel)
        register_distance, register_improvement = extract_register_fit(candidate.panel)
        key = _sort_key(
            candidate,
            move_preserved,
            move_confidence,
            register_distance,
            register_improvement,
        )
        extracted.append(
            (
                key,
                candidate,
                move_preserved,
                move_confidence,
                register_distance,
                register_improvement,
            )
        )

    extracted.sort(key=lambda item: item[0])
    ranked = tuple(
        RankedCandidate(
            candidate=candidate,
            rank=rank,
            move_preserved=move_preserved,
            move_confidence=move_confidence,
            register_distance=register_distance,
            register_improvement=register_improvement,
        )
        for rank, (
            _key,
            candidate,
            move_preserved,
            move_confidence,
            register_distance,
            register_improvement,
        ) in enumerate(extracted, start=1)
    )
    return RerankedProposal(
        visible=ranked,
        hidden=filtered.hidden,
        hidden_count=filtered.hidden_count,
        gate_active=filtered.gate_active,
        threshold=filtered.threshold,
        ordering_kind=ORDERING_KIND,
        criteria=RERANK_CRITERIA,
        note=ORDERING_NOTE,
    )


def rerank_proposal(
    proposal: Proposal,
    *,
    threshold: float,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> RerankedProposal:
    """Filter a :class:`generation.propose.Proposal` (VF-08) and rerank its visible candidates."""
    if not isinstance(proposal, Proposal):
        raise TypeError(f"proposal must be Proposal, got {type(proposal).__name__}")
    filtered = filter_proposal(proposal, threshold=threshold, results_dir=results_dir)
    return rerank_filtered(filtered)
