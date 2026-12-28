"""Bidirectional entailment meaning-preservation check (VF-02).

Deterministic, stdlib-only meaning-preservation verification axis for proposal
candidates, consuming :class:`analysis.entailment.EntailmentResult` (SP-03),
:func:`analysis.signal_gates.gate_passed` (SF-04), and
:class:`service.verify_panel.AxisEntry` (VF-07), and emitting axis entries
directly consumable by :func:`service.proposal_filter.meaning_axis_fails` and
:func:`service.proposal_filter.filter_candidates` (VF-08).

Invariants enforced:

- **I5 (expert decides):** reports bidirectional entailment on a single axis;
  never auto-applies candidates.
- **I6 (gated capabilities default off):** :func:`meaning_axis_entry` checks
  ``experiments/results/G-08.md`` by default and returns
  ``status="not_available"`` without invoking ``entailment_fn`` until G-08
  reads ``passed``.
- **I8 (no aggregate score):** computes only the weakest-link bidirectional
  entailment probability for the ``"Meaning preserved"`` axis; never combines
  across verification axes.
- **I9 (local-only):** pure stdlib plus local modules, zero network calls.

Unwired in live proposal UI and default ``build_panel`` by design until
UX-01/UX-02 UI wiring and gate G-08 pass. Two entailment calls per candidate
pair, ``O(1)`` memory, zero corpus loops.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path

from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    EntailmentResult,
)
from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from service.verify_panel import ARCHITECTURE_ANCHOR, AxisEntry

G08_GATE = "G-08"
MEANING_AXIS = "Meaning preserved"
IMPLEMENTATION = "service/meaning_check.py"
METHOD_LINK = ARCHITECTURE_ANCHOR

_GATE_BLOCKED_NOTE = "gate G-08 has not passed (I6)"
_MISSING_CHECKER_NOTE = "entailment_fn not provided; cannot check meaning preservation"
_OK_NOTE = "bidirectional entailment (original <-> candidate); G-08 gated"


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty, non-whitespace string")
    return value


def _direction_dict(result: EntailmentResult) -> dict[str, object]:
    return {
        "label": result.label,
        "entailment_prob": float(result.entailment_prob),
        "neutral_prob": float(result.neutral_prob),
        "contradiction_prob": float(result.contradiction_prob),
        "rationale": result.rationale,
    }


def _validate_contra_veto(contra_veto: float | None) -> float | None:
    if contra_veto is None:
        return None
    if isinstance(contra_veto, bool) or not isinstance(contra_veto, (int, float)):
        raise TypeError(
            f"contra_veto must be a finite number in (0.0, 1.0] or None, got {type(contra_veto).__name__}"
        )
    value = float(contra_veto)
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError("contra_veto must be a finite number in (0.0, 1.0]")
    return value


@dataclass(frozen=True)
class BidirectionalEntailment:
    """Bidirectional entailment outcome for one (original, candidate) pair."""

    forward: EntailmentResult
    backward: EntailmentResult
    entailment: float
    preserved: bool
    contradicted: bool
    max_contradiction_prob: float = 0.0
    contra_veto_triggered: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "preserved": self.preserved,
            "entailment": self.entailment,
            "contradicted": self.contradicted,
            "max_contradiction_prob": self.max_contradiction_prob,
            "contra_veto_triggered": self.contra_veto_triggered,
            "forward": _direction_dict(self.forward),
            "backward": _direction_dict(self.backward),
        }


def check_meaning_preservation(
    original: str,
    candidate: str,
    *,
    entailment_fn: Callable[[str, str], EntailmentResult],
    contra_veto: float | None = None,
) -> BidirectionalEntailment:
    """Run bidirectional entailment: ``original -> candidate`` then ``candidate -> original``."""
    _require_nonempty_str("original", original)
    _require_nonempty_str("candidate", candidate)
    if not callable(entailment_fn):
        raise TypeError("entailment_fn must be callable")
    veto_threshold = _validate_contra_veto(contra_veto)

    forward = entailment_fn(original, candidate)
    if not isinstance(forward, EntailmentResult):
        raise TypeError("entailment_fn must return an EntailmentResult")

    backward = entailment_fn(candidate, original)
    if not isinstance(backward, EntailmentResult):
        raise TypeError("entailment_fn must return an EntailmentResult")

    entailment = min(float(forward.entailment_prob), float(backward.entailment_prob))
    preserved = forward.label == LABEL_ENTAILS and backward.label == LABEL_ENTAILS
    contradicted = forward.label == LABEL_CONTRADICTS or backward.label == LABEL_CONTRADICTS
    max_contradiction_prob = max(
        float(forward.contradiction_prob),
        float(backward.contradiction_prob),
    )
    contra_veto_triggered = (
        veto_threshold is not None and max_contradiction_prob >= veto_threshold
    )
    if contra_veto_triggered:
        preserved = False
        contradicted = True
        entailment = 0.0

    return BidirectionalEntailment(
        forward=forward,
        backward=backward,
        entailment=entailment,
        preserved=preserved,
        contradicted=contradicted,
        max_contradiction_prob=max_contradiction_prob,
        contra_veto_triggered=contra_veto_triggered,
    )


def meaning_axis_entry(
    original: str,
    candidate: str,
    *,
    entailment_fn: Callable[[str, str], EntailmentResult] | None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    require_gate: bool = True,
    contra_veto: float | None = None,
) -> AxisEntry:
    """Build the G-08-gated ``Meaning preserved`` :class:`AxisEntry` for one passage pair."""
    if not isinstance(require_gate, bool):
        raise TypeError(f"require_gate must be a bool, got {type(require_gate).__name__}")
    veto_threshold = _validate_contra_veto(contra_veto)

    if require_gate and not gate_passed(Path(results_dir) / f"{G08_GATE}.md"):
        return AxisEntry(
            axis=MEANING_AXIS,
            status="not_available",
            value=None,
            confidence=None,
            method_link=METHOD_LINK,
            implementation=IMPLEMENTATION,
            note=_GATE_BLOCKED_NOTE,
        )

    if entailment_fn is None:
        return AxisEntry(
            axis=MEANING_AXIS,
            status="not_available",
            value=None,
            confidence=None,
            method_link=METHOD_LINK,
            implementation=IMPLEMENTATION,
            note=_MISSING_CHECKER_NOTE,
        )

    result = check_meaning_preservation(
        original,
        candidate,
        entailment_fn=entailment_fn,
        contra_veto=veto_threshold,
    )
    return AxisEntry(
        axis=MEANING_AXIS,
        status="ok",
        value=result.to_dict(),
        confidence=f"{result.entailment:.4f}",
        method_link=METHOD_LINK,
        implementation=IMPLEMENTATION,
        note=_OK_NOTE,
    )
