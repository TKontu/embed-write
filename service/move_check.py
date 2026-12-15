"""Move-preservation check for proposal verification (VF-01).

Deterministic, stdlib-only move-preservation checking combining a fast
classifier hook and an optional slow-layer confirmation hook, following
``LY-04`` precedence (:mod:`analysis.reconcile_layers`: confirmed supersedes
provisional while retaining both predictions and ``layers_agree`` without
combining confidences), respecting ``G-02``/``G-05`` gating (I6), and emitting
:class:`service.verify_panel.AxisEntry` objects directly consumable by
:class:`service.verify_panel.VerificationPanel` (VF-07) and
:func:`service.proposal_rerank.extract_move_fit` / ``rerank_filtered`` (VF-09).

Invariants enforced:

- **I5 (expert decides):** move preservation is reported per candidate with
  fast/slow predictions and agreement state; never auto-applied or turned into
  a pass/fail gate.
- **I6 (gated capabilities default off):** :func:`move_axis_entry` requires
  ``experiments/results/G-02.md`` and ``experiments/results/G-05.md`` to read
  ``passed`` by default (``require_gate=True``), returning
  ``status="not_available"`` without invoking either hook otherwise.
- **I8 (no aggregate score):** never averages or blends fast and slow
  confidences; reports only the ``Move preserved`` axis with zero combined or
  composite quality fields (VF-10 lint clean).
- **I9 (local-only):** stdlib plus local modules, zero network calls.

Connections and scale:
    Consumes ``DEFAULT_RESULTS_DIR`` and ``gate_passed``
    (``analysis/signal_gates.py``, SF-04) and ``AxisEntry`` /
    ``ARCHITECTURE_ANCHOR`` (``service/verify_panel.py``, VF-07); follows
    ``LY-04`` confirmed-over-provisional precedence; emits ``AxisEntry``
    directly compatible with ``service.proposal_rerank.extract_move_fit`` /
    ``rerank_filtered`` (VF-09). Unwired in live proposal UI and default
    ``build_panel(original, candidate)`` by design until ``UX-01``/``UX-02``
    UI wiring and gates ``G-02``/``G-05`` pass. Single-candidate ``O(1)``
    evaluation with zero corpus loops.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from service.verify_panel import ARCHITECTURE_ANCHOR, AxisEntry

__all__ = [
    "G02_GATE",
    "G05_GATE",
    "IMPLEMENTATION",
    "LAYER_CONFIRMED",
    "LAYER_PROVISIONAL",
    "LAYERS",
    "METHOD_LINK",
    "MOVE_AXIS",
    "MovePrediction",
    "MovePreservationResult",
    "REQUIRED_GATES",
    "check_move_preservation",
    "move_axis_entry",
]

G02_GATE = "G-02"
G05_GATE = "G-05"
REQUIRED_GATES: tuple[str, ...] = (G02_GATE, G05_GATE)
MOVE_AXIS = "Move preserved"
IMPLEMENTATION = "service/move_check.py"
METHOD_LINK = ARCHITECTURE_ANCHOR
LAYER_PROVISIONAL = "provisional"
LAYER_CONFIRMED = "confirmed"
LAYERS: tuple[str, ...] = (LAYER_PROVISIONAL, LAYER_CONFIRMED)


def _validate_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty, non-whitespace string")
    return value


@dataclass(frozen=True)
class MovePrediction:
    """Single-layer move prediction from either the fast or slow analysis layer."""

    move: str
    confidence: float
    layer: str
    source: str = ""
    rationale: str = ""

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.move, "move")
        if isinstance(self.confidence, bool) or not isinstance(
            self.confidence, (int, float)
        ):
            raise TypeError(
                f"confidence must be a finite real number in [0.0, 1.0], "
                f"got {type(self.confidence).__name__}"
            )
        conf = float(self.confidence)
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError(
                f"confidence must be finite and in [0.0, 1.0], got {self.confidence!r}"
            )
        object.__setattr__(self, "confidence", conf)

        if not isinstance(self.layer, str):
            raise TypeError(f"layer must be a str, got {type(self.layer).__name__}")
        if self.layer not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS!r}, got {self.layer!r}")

        if not isinstance(self.source, str):
            raise TypeError(f"source must be a str, got {type(self.source).__name__}")
        if not isinstance(self.rationale, str):
            raise TypeError(
                f"rationale must be a str, got {type(self.rationale).__name__}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "move": self.move,
            "confidence": self.confidence,
            "layer": self.layer,
            "source": self.source,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class MovePreservationResult:
    """Move-preservation outcome retaining both fast and optional slow predictions."""

    intended_move: str
    preserved: bool
    predicted_move: str
    confidence: float
    layer: str
    fast: MovePrediction
    slow: MovePrediction | None
    layers_agree: bool | None

    def to_dict(self) -> dict[str, object]:
        return {
            "preserved": self.preserved,
            "confidence": self.confidence,
            "intended_move": self.intended_move,
            "predicted_move": self.predicted_move,
            "layer": self.layer,
            "layers_agree": self.layers_agree,
            "fast": self.fast.to_dict(),
            "slow": self.slow.to_dict() if self.slow is not None else None,
        }


def check_move_preservation(
    candidate: str,
    *,
    intended_move: str,
    classifier_fn: Callable[[str], MovePrediction],
    slow_confirm_fn: Callable[[str, str], MovePrediction | None] | None = None,
) -> MovePreservationResult:
    """Check whether ``candidate`` performs ``intended_move`` using fast + optional slow layer.

    Follows ``LY-04`` precedence: when ``slow_confirm_fn`` returns a
    :class:`MovePrediction`, its prediction supersedes ``fast`` as the effective
    prediction while both ``fast`` and ``slow`` (plus ``layers_agree``) are
    retained. Never averages or blends ``fast.confidence`` and ``slow.confidence``
    (invariant I8).
    """
    _validate_nonempty_str(candidate, "candidate")
    _validate_nonempty_str(intended_move, "intended_move")
    if not callable(classifier_fn):
        raise TypeError(
            f"classifier_fn must be callable, got {type(classifier_fn).__name__}"
        )
    if slow_confirm_fn is not None and not callable(slow_confirm_fn):
        raise TypeError(
            f"slow_confirm_fn must be None or callable, got {type(slow_confirm_fn).__name__}"
        )

    fast = classifier_fn(candidate)
    if not isinstance(fast, MovePrediction):
        raise TypeError(
            f"classifier_fn must return MovePrediction, got {type(fast).__name__}"
        )
    if fast.layer != LAYER_PROVISIONAL:
        raise ValueError(
            f"classifier_fn must return layer {LAYER_PROVISIONAL!r}, got {fast.layer!r}"
        )

    slow: MovePrediction | None = None
    if slow_confirm_fn is not None:
        slow = slow_confirm_fn(candidate, intended_move)
        if slow is not None:
            if not isinstance(slow, MovePrediction):
                raise TypeError(
                    "slow_confirm_fn must return MovePrediction or None, "
                    f"got {type(slow).__name__}"
                )
            if slow.layer != LAYER_CONFIRMED:
                raise ValueError(
                    f"slow_confirm_fn must return layer {LAYER_CONFIRMED!r}, "
                    f"got {slow.layer!r}"
                )

    effective = slow if slow is not None else fast
    layers_agree = None if slow is None else (fast.move == slow.move)
    return MovePreservationResult(
        intended_move=intended_move,
        preserved=(effective.move == intended_move),
        predicted_move=effective.move,
        confidence=float(effective.confidence),
        layer=effective.layer,
        fast=fast,
        slow=slow,
        layers_agree=layers_agree,
    )


def _validate_required_gates(required_gates: object) -> tuple[str, ...]:
    if isinstance(required_gates, (str, bytes)) or not isinstance(
        required_gates, Sequence
    ):
        raise TypeError(
            "required_gates must be a sequence of gate name strings, "
            f"got {type(required_gates).__name__}"
        )
    if not required_gates:
        raise ValueError("required_gates must not be empty")
    validated: list[str] = []
    for gate in required_gates:
        validated.append(_validate_nonempty_str(gate, "required_gates item"))
    return tuple(validated)


def move_axis_entry(
    candidate: str,
    *,
    intended_move: str,
    classifier_fn: Callable[[str], MovePrediction] | None,
    slow_confirm_fn: Callable[[str, str], MovePrediction | None] | None = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    require_gate: bool = True,
    required_gates: Sequence[str] = REQUIRED_GATES,
) -> AxisEntry:
    """Build a ``Move preserved`` :class:`AxisEntry` for a verification panel.

    Respects gates ``G-02`` and ``G-05`` by default (``require_gate=True``,
    invariant I6): when any required gate does not read ``passed``, returns
    ``status="not_available"`` without invoking ``classifier_fn`` or
    ``slow_confirm_fn``. Also returns ``status="not_available"`` when
    ``classifier_fn`` is ``None``.
    """
    if not isinstance(require_gate, bool):
        raise TypeError(
            f"require_gate must be a bool, got {type(require_gate).__name__}"
        )
    gates = _validate_required_gates(required_gates)

    if require_gate:
        results_path = Path(results_dir)
        unpassed = [g for g in gates if not gate_passed(results_path / f"{g}.md")]
        if unpassed:
            return AxisEntry(
                axis=MOVE_AXIS,
                status="not_available",
                value=None,
                confidence=None,
                method_link=METHOD_LINK,
                implementation=IMPLEMENTATION,
                note=f"gates not passed (I6): {', '.join(unpassed)}",
            )

    if classifier_fn is None:
        return AxisEntry(
            axis=MOVE_AXIS,
            status="not_available",
            value=None,
            confidence=None,
            method_link=METHOD_LINK,
            implementation=IMPLEMENTATION,
            note="no move classifier provided",
        )

    result = check_move_preservation(
        candidate,
        intended_move=intended_move,
        classifier_fn=classifier_fn,
        slow_confirm_fn=slow_confirm_fn,
    )
    return AxisEntry(
        axis=MOVE_AXIS,
        status="ok",
        value=result.to_dict(),
        confidence=f"{result.confidence:.4f}",
        method_link=METHOD_LINK,
        implementation=IMPLEMENTATION,
        note=(
            f"move preservation ({result.layer} layer) for intended move "
            f"{result.intended_move!r}; reported only, not a verdict (I5)"
        ),
    )
