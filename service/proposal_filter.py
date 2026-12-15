"""Verification-panel proposal filter (VF-08).

Deterministic, stdlib-only candidate filter consuming
:class:`service.verify_panel.VerificationPanel` (VF-07),
:class:`generation.propose.Proposal` (GE-03), and
:func:`analysis.signal_gates.gate_passed` (SF-04).

Invariants enforced:

- **I5 (expert decides):** candidates are never silently dropped or auto-applied;
  hidden candidates are counted (``hidden_count``) and remain viewable on request
  via ``hidden`` or ``all_candidates(include_hidden=True)``.
- **I6 (gated capabilities default off):** filtering activates only when gate
  ``G-08`` reads ``passed``; otherwise every candidate is shown with
  ``hidden_count == 0`` and ``gate_active == False`` (G-08 fallback).
- **I8 (no aggregate score):** only the ``"Meaning preserved"`` axis is checked;
  no axes are combined, weighted, or ranked.
- **I9 (local-only):** pure stdlib plus local modules, zero network calls.

Unwired in live UI by design until UX-01/UX-02 UI wiring and gate G-08 pass.
Single pass over one proposal's candidates (``O(n)`` time and memory, bounded
by the proposal's candidate count; no corpus loops).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from generation.propose import Proposal
from service.verify_panel import VerificationPanel

G08_GATE = "G-08"
MEANING_AXIS = "Meaning preserved"
HIDDEN_REASON_MEANING = "meaning_preservation_below_threshold"


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a finite number in [0.0, 1.0]")
    value = float(threshold)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("threshold must be a finite number in [0.0, 1.0]")
    return value


@dataclass(frozen=True)
class FilteredCandidate:
    """One candidate paired with its verification panel and filter visibility."""

    index: int
    text: str
    panel: VerificationPanel
    hidden: bool
    reason: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "text": self.text,
            "panel": self.panel.to_dict(),
            "hidden": self.hidden,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FilteredProposal:
    """Partition of proposal candidates into visible and viewable-on-request hidden sets."""

    visible: tuple[FilteredCandidate, ...]
    hidden: tuple[FilteredCandidate, ...]
    hidden_count: int
    gate_active: bool
    threshold: float

    @property
    def total_count(self) -> int:
        return len(self.visible) + len(self.hidden)

    def all_candidates(self, include_hidden: bool = False) -> tuple[FilteredCandidate, ...]:
        """Return visible candidates, or all candidates merged in original index order."""
        if not include_hidden:
            return self.visible
        return tuple(sorted((*self.visible, *self.hidden), key=lambda item: item.index))

    def to_dict(self, include_hidden: bool = False) -> dict[str, object]:
        payload: dict[str, object] = {
            "visible": [item.to_dict() for item in self.visible],
            "hidden_count": self.hidden_count,
            "total_count": self.total_count,
            "gate_active": self.gate_active,
            "threshold": self.threshold,
        }
        if include_hidden:
            payload["hidden"] = [item.to_dict() for item in self.hidden]
        return payload


def meaning_axis_fails(panel: VerificationPanel, threshold: float) -> bool:
    """Return True iff the panel's ``Meaning preserved`` axis is ok and fails ``threshold``."""
    if not isinstance(panel, VerificationPanel):
        raise TypeError("panel must be a VerificationPanel")
    cutoff = _validate_threshold(threshold)
    try:
        entry = panel.entry(MEANING_AXIS)
    except KeyError:
        return False
    if entry.status != "ok" or not isinstance(entry.value, dict):
        return False
    value = entry.value
    if "entailment" in value:
        entailment = value["entailment"]
        if isinstance(entailment, bool) or not isinstance(entailment, (int, float)):
            return False
        entailment_val = float(entailment)
        if not math.isfinite(entailment_val):
            return False
        return entailment_val < cutoff
    if "preserved" in value and isinstance(value["preserved"], bool):
        return value["preserved"] is False
    return False


def filter_candidates(
    candidates: Sequence[str],
    panels: Sequence[VerificationPanel],
    *,
    threshold: float,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> FilteredProposal:
    """Filter candidate rewrites using only the G-08-gated ``Meaning preserved`` axis."""
    if isinstance(candidates, (str, bytes)):
        raise TypeError("candidates must be a sequence of str, not a bare string")
    cutoff = _validate_threshold(threshold)
    cand_tuple = tuple(candidates)
    panel_tuple = tuple(panels)
    if len(cand_tuple) != len(panel_tuple):
        raise ValueError(
            f"candidates and panels length mismatch: {len(cand_tuple)} != {len(panel_tuple)}"
        )
    for item in cand_tuple:
        if not isinstance(item, str):
            raise TypeError(f"candidate must be str, got {type(item).__name__}")
    for panel in panel_tuple:
        if not isinstance(panel, VerificationPanel):
            raise TypeError(f"panel must be VerificationPanel, got {type(panel).__name__}")

    gate_active = gate_passed(Path(results_dir) / f"{G08_GATE}.md")
    if not gate_active:
        visible = tuple(
            FilteredCandidate(index=idx, text=text, panel=panel, hidden=False, reason=None)
            for idx, (text, panel) in enumerate(zip(cand_tuple, panel_tuple))
        )
        return FilteredProposal(
            visible=visible,
            hidden=(),
            hidden_count=0,
            gate_active=False,
            threshold=cutoff,
        )

    visible_list: list[FilteredCandidate] = []
    hidden_list: list[FilteredCandidate] = []
    for idx, (text, panel) in enumerate(zip(cand_tuple, panel_tuple)):
        if meaning_axis_fails(panel, cutoff):
            hidden_list.append(
                FilteredCandidate(
                    index=idx,
                    text=text,
                    panel=panel,
                    hidden=True,
                    reason=HIDDEN_REASON_MEANING,
                )
            )
        else:
            visible_list.append(
                FilteredCandidate(
                    index=idx,
                    text=text,
                    panel=panel,
                    hidden=False,
                    reason=None,
                )
            )

    hidden_tuple = tuple(hidden_list)
    return FilteredProposal(
        visible=tuple(visible_list),
        hidden=hidden_tuple,
        hidden_count=len(hidden_tuple),
        gate_active=True,
        threshold=cutoff,
    )


def filter_proposal(
    proposal: Proposal,
    *,
    threshold: float,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> FilteredProposal:
    """Filter a :class:`generation.propose.Proposal` through :func:`filter_candidates`."""
    if not isinstance(proposal, Proposal):
        raise TypeError(f"proposal must be Proposal, got {type(proposal).__name__}")
    return filter_candidates(
        proposal.candidates,
        proposal.panels,
        threshold=threshold,
        results_dir=results_dir,
    )
