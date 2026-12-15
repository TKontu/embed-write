"""Register-fit before-and-after distance check for proposal verification (VF-04).

Deterministic, stdlib-only comparison of cosine style distance to a genre
register profile (:class:`analysis.register_profile.GenreRegisterProfile`,
RG-01/RG-05) before and after a proposed rewrite, emitting an
:class:`service.verify_panel.AxisEntry` directly consumable by
:class:`service.verify_panel.VerificationPanel` (VF-07) and
:func:`service.proposal_rerank.extract_register_fit` (VF-09).

Invariants enforced:

- **I2 (no cross-level comparison):** delegates to
  :func:`analysis.register_profile.assess_register_fit`, propagating
  :class:`analysis.register_profile.CrossLevelError` on level mismatch.
- **I5 (expert decides):** distance before/after and signed delta/improvement
  are reported as separate measurements; never auto-applied or turned into a
  pass/fail verdict.
- **I6 (gated capabilities default off):** :func:`register_fit_axis_entry`
  requires ``experiments/results/G-06.md`` to read ``passed`` by default
  (``require_gate=True``), returning ``status="not_available"`` with null value
  and confidence otherwise.
- **I8 (no aggregate score):** reports only the Register fit axis; zero
  combined or composite quality fields (VF-10 lint clean).
- **I9 (local-only):** stdlib plus local modules, zero network calls.

Connections and scale:
    Consumes ``GenreRegisterProfile``, ``assess_register_fit``, and
    ``CrossLevelError`` (``analysis/register_profile.py``), ``DEFAULT_RESULTS_DIR``
    and ``gate_passed`` (``analysis/signal_gates.py``), and ``AxisEntry`` /
    ``ARCHITECTURE_ANCHOR`` (``service/verify_panel.py``). Unwired in live
    proposal UI and default ``build_panel(original, candidate)`` by design
    until ``UX-01``/``UX-02`` UI wiring and gate ``G-06`` pass. Single-candidate
    ``O(dim)`` comparison with zero corpus loops.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from analysis.register_profile import (
    CrossLevelError,
    GenreRegisterProfile,
    assess_register_fit,
)
from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from service.verify_panel import ARCHITECTURE_ANCHOR, AxisEntry

__all__ = [
    "CrossLevelError",
    "G06_GATE",
    "IMPLEMENTATION",
    "METHOD_LINK",
    "REGISTER_AXIS",
    "RegisterFitComparison",
    "compare_register_fit",
    "register_fit_axis_entry",
]

G06_GATE = "G-06"
REGISTER_AXIS = "Register fit"
IMPLEMENTATION = "service/register_fit_check.py"
METHOD_LINK = ARCHITECTURE_ANCHOR


@dataclass(frozen=True)
class RegisterFitComparison:
    """Frozen before-and-after cosine distance to a ``(genre, move)`` profile."""

    genre: str
    move: str
    level: str
    distance_before: float
    distance_after: float
    delta: float
    improvement: float
    z_distance_before: float | None
    z_distance_after: float | None
    confidence: float
    document_support: int
    sufficient_support: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "genre": self.genre,
            "move": self.move,
            "level": self.level,
            "distance_before": self.distance_before,
            "distance_after": self.distance_after,
            "delta": self.delta,
            "improvement": self.improvement,
            "z_distance_before": self.z_distance_before,
            "z_distance_after": self.z_distance_after,
            "confidence": self.confidence,
            "document_support": self.document_support,
            "sufficient_support": self.sufficient_support,
        }


def compare_register_fit(
    profile: GenreRegisterProfile,
    *,
    level: str,
    move: str,
    original_vector: Sequence[float],
    candidate_vector: Sequence[float],
    node_id: str = "proposal",
) -> RegisterFitComparison | None:
    """Compare cosine style distance to ``profile`` before and after a rewrite.

    Propagates :class:`CrossLevelError` if ``level != profile.level`` (I2),
    raises ``TypeError`` if ``profile`` is not a ``GenreRegisterProfile``, and
    raises ``ValueError`` on invalid ``node_id``, ``level``, ``move``, or
    malformed/mismatched vectors. Returns ``None`` if ``move`` is absent from
    ``profile`` (unknown moves are never guessed).
    """
    if not isinstance(profile, GenreRegisterProfile):
        raise TypeError(
            f"profile must be a GenreRegisterProfile, got {type(profile).__name__}"
        )
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValueError("node_id must be a non-empty string")

    before = assess_register_fit(
        profile,
        node_id=f"{node_id}:before",
        level=level,
        move=move,
        vector=original_vector,
    )
    after = assess_register_fit(
        profile,
        node_id=f"{node_id}:after",
        level=level,
        move=move,
        vector=candidate_vector,
    )
    if before is None or after is None:
        return None

    delta = after.distance - before.distance
    improvement = before.distance - after.distance
    return RegisterFitComparison(
        genre=before.genre,
        move=before.move,
        level=before.level,
        distance_before=before.distance,
        distance_after=after.distance,
        delta=delta,
        improvement=improvement,
        z_distance_before=before.z_distance,
        z_distance_after=after.z_distance,
        confidence=before.confidence,
        document_support=before.document_support,
        sufficient_support=before.sufficient_support,
    )


def register_fit_axis_entry(
    profile: GenreRegisterProfile | None,
    *,
    level: str,
    move: str,
    original_vector: Sequence[float],
    candidate_vector: Sequence[float],
    node_id: str = "proposal",
    results_dir: Path = DEFAULT_RESULTS_DIR,
    require_gate: bool = True,
) -> AxisEntry:
    """Build a ``Register fit`` :class:`AxisEntry` for a verification panel.

    Respects gate ``G-06`` by default (``require_gate=True``, invariant I6):
    when ``G-06.md`` does not read ``passed``, returns ``status="not_available"``
    without guessing any value. Also returns ``status="not_available"`` when
    ``profile`` is ``None`` or ``move`` is absent from ``profile``.
    """
    if not isinstance(require_gate, bool):
        raise TypeError(
            f"require_gate must be a bool, got {type(require_gate).__name__}"
        )

    if require_gate and not gate_passed(Path(results_dir) / f"{G06_GATE}.md"):
        return AxisEntry(
            axis=REGISTER_AXIS,
            status="not_available",
            value=None,
            confidence=None,
            method_link=METHOD_LINK,
            implementation=IMPLEMENTATION,
            note="gate G-06 has not passed (I6)",
        )

    if profile is None:
        return AxisEntry(
            axis=REGISTER_AXIS,
            status="not_available",
            value=None,
            confidence=None,
            method_link=METHOD_LINK,
            implementation=IMPLEMENTATION,
            note="no genre register profile provided",
        )

    comparison = compare_register_fit(
        profile,
        level=level,
        move=move,
        original_vector=original_vector,
        candidate_vector=candidate_vector,
        node_id=node_id,
    )
    if comparison is None:
        return AxisEntry(
            axis=REGISTER_AXIS,
            status="not_available",
            value=None,
            confidence=None,
            method_link=METHOD_LINK,
            implementation=IMPLEMENTATION,
            note=f"unknown move {move!r} not in genre profile {profile.genre!r}",
        )

    return AxisEntry(
        axis=REGISTER_AXIS,
        status="ok",
        value=comparison.to_dict(),
        confidence=f"{comparison.confidence:.4f}",
        method_link=METHOD_LINK,
        implementation=IMPLEMENTATION,
        note=(
            f"cosine distance to {comparison.genre}/{comparison.move} "
            f"({comparison.level}) profile before/after; reported only, "
            "not a verdict (I5)"
        ),
    )
