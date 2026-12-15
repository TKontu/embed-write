"""Verification panel (VF-07): each axis side by side, with value, confidence and method link.

``build_panel(original, candidate)`` returns one :class:`VerificationPanel` holding an ordered
tuple of :class:`AxisEntry`, one per axis of the §5.9 table in ``docs/architecture.md``, in that
table's order. Each axis is a separate, separately validated check: an entry carries its own
value, its own confidence label and a link to the method that defines it. Nothing here combines,
weights, ranks or summarises the axes (VF-10), and the panel never names a preferred candidate.

Axes with no implementation yet (VF-01 move, VF-02 meaning, VF-04 register, VF-05 grammar) are
present with ``status="not_available"``, ``value=None`` and ``confidence=None`` -- never omitted
and never guessed, so a consumer cannot mistake an absent check for a passing one.

Implemented axes:

- **Support preserved** -- :func:`service.support_check.support_diff`. Value:
  ``{"preserved": bool, "missing": {token: count}, "added": {token: count}}``. Confidence
  ``"deterministic-literal"``: the check is an exact token multiset diff, so only literal numbers,
  units, links and citation keys are covered; the "still entailed" path (a paraphrased number, a
  converted unit) is not checked and waits for VF-02/G-08 (see the entry's ``note``).
- **Length delta** -- :func:`service.length_delta.length_delta`. Value: the ``LengthDelta`` fields
  (word/character counts, signed deltas, candidate/original ratios). Confidence
  ``"deterministic"``: counting is exact; the numbers are reported, not judged.

The panel-level ``methods`` tuple links ``docs/methods/llm-not-final-judge.md`` (VF-11): an LLM is
not the final judge of a candidate's quality, the expert decides.

Unwired by design until UX-01/VF-08 consume ``build_panel``. Inputs are a single passage pair; no
corpus loops, no I/O, no network.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from service.length_delta import length_delta
from service.support_check import support_diff

ARCHITECTURE_ANCHOR = "docs/architecture.md#59-proposals-and-verification"
METHODS_DOC = "docs/methods/llm-not-final-judge.md"

#: (axis label, todo item) in the order of the §5.9 table.
AXIS_ORDER: tuple[str, ...] = (
    "Move preserved",
    "Meaning preserved",
    "Support preserved",
    "Register fit",
    "Grammar",
    "Length delta",
)

_AXIS_ITEMS = {
    "Move preserved": "VF-01",
    "Meaning preserved": "VF-02",
    "Support preserved": "VF-03",
    "Register fit": "VF-04",
    "Grammar": "VF-05",
    "Length delta": "VF-06",
}

_SUPPORT_NOTE = (
    "literal token diff only (numbers with units, percentages, links, citation keys); "
    "the \"still entailed\" path -- paraphrased numbers, converted units -- is not checked "
    "and waits for VF-02/G-08"
)
_LENGTH_NOTE = "reported counts and deltas; no threshold, verdict or judgment"


@dataclass(frozen=True)
class AxisEntry:
    """One verification axis: its own value, confidence and method link. Never combined."""

    axis: str
    status: str
    value: dict[str, Any] | None
    confidence: str | None
    method_link: str
    implementation: str | None
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "status": self.status,
            "value": self.value,
            "confidence": self.confidence,
            "method_link": self.method_link,
            "implementation": self.implementation,
            "note": self.note,
        }


@dataclass(frozen=True)
class VerificationPanel:
    """All §5.9 axes for one (original, candidate) pair, side by side and in table order."""

    axes: tuple[AxisEntry, ...]
    methods: tuple[str, ...]

    def entry(self, axis: str) -> AxisEntry:
        """Return the entry for ``axis`` (the §5.9 label); ``KeyError`` if absent."""
        for entry in self.axes:
            if entry.axis == axis:
                return entry
        raise KeyError(axis)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axes": [entry.to_dict() for entry in self.axes],
            "methods": list(self.methods),
        }


def _support_entry(original: str, candidate: str) -> AxisEntry:
    diff = support_diff(original, candidate)
    return AxisEntry(
        axis="Support preserved",
        status="ok",
        value={
            "preserved": diff.preserved,
            "missing": dict(sorted(diff.missing.items())),
            "added": dict(sorted(diff.added.items())),
        },
        confidence="deterministic-literal",
        method_link=ARCHITECTURE_ANCHOR,
        implementation="service/support_check.py",
        note=_SUPPORT_NOTE,
    )


def _length_entry(original: str, candidate: str) -> AxisEntry:
    delta = length_delta(original, candidate)
    return AxisEntry(
        axis="Length delta",
        status="ok",
        value=asdict(delta),
        confidence="deterministic",
        method_link=ARCHITECTURE_ANCHOR,
        implementation="service/length_delta.py",
        note=_LENGTH_NOTE,
    )


_BUILDERS: dict[str, Callable[[str, str], AxisEntry]] = {
    "Support preserved": _support_entry,
    "Length delta": _length_entry,
}

_OPTIONAL_AXES: frozenset[str] = frozenset(
    axis for axis in AXIS_ORDER if axis not in _BUILDERS
)


def _unavailable(axis: str) -> AxisEntry:
    return AxisEntry(
        axis=axis,
        status="not_available",
        value=None,
        confidence=None,
        method_link=ARCHITECTURE_ANCHOR,
        implementation=None,
        note=f"no implementation yet ({_AXIS_ITEMS[axis]})",
    )


def build_panel(
    original: str,
    candidate: str,
    *,
    axis_entries: Mapping[str, AxisEntry] | None = None,
) -> VerificationPanel:
    """Assemble the verification panel for one passage pair; one entry per §5.9 axis."""
    validated_entries: dict[str, AxisEntry] = {}
    if axis_entries is not None:
        if not isinstance(axis_entries, Mapping):
            raise TypeError(
                f"axis_entries must be a Mapping, got {type(axis_entries).__name__}"
            )
        for key, entry in axis_entries.items():
            if not isinstance(key, str) or key not in _OPTIONAL_AXES:
                if key in _BUILDERS:
                    raise ValueError(
                        f"cannot override deterministic axis {key!r} via axis_entries"
                    )
                raise ValueError(f"unknown or non-optional axis {key!r}")
            if not isinstance(entry, AxisEntry):
                raise TypeError(
                    f"axis_entries[{key!r}] must be an AxisEntry, "
                    f"got {type(entry).__name__}"
                )
            if entry.axis != key:
                raise ValueError(
                    f"axis_entries[{key!r}] has mismatched entry.axis {entry.axis!r}"
                )
            validated_entries[key] = entry

    entries = tuple(
        _BUILDERS[axis](original, candidate)
        if axis in _BUILDERS
        else validated_entries.get(axis, _unavailable(axis))
        for axis in AXIS_ORDER
    )
    return VerificationPanel(axes=entries, methods=(METHODS_DOC,))


def _prepare_axis_kwargs(
    name: str,
    kwargs: Mapping[str, Any],
    *,
    require_gate: bool,
    results_dir: Path | None,
) -> dict[str, Any]:
    if not isinstance(kwargs, Mapping):
        raise TypeError(f"{name} must be a Mapping, got {type(kwargs).__name__}")
    prepared = dict(kwargs)
    prepared.setdefault("require_gate", require_gate)
    if results_dir is not None:
        prepared.setdefault("results_dir", results_dir)
    return prepared


def build_full_panel(
    original: str,
    candidate: str,
    *,
    move_kwargs: Mapping[str, Any] | None = None,
    meaning_kwargs: Mapping[str, Any] | None = None,
    register_kwargs: Mapping[str, Any] | None = None,
    grammar_kwargs: Mapping[str, Any] | None = None,
    results_dir: Path | None = None,
    require_gate: bool = True,
) -> VerificationPanel:
    """Assemble a verification panel, lazily invoking any configured gated axes.

    Each optional axis (``Move preserved``, ``Meaning preserved``, ``Register fit``,
    ``Grammar``) is imported lazily and invoked only when its ``*_kwargs`` mapping
    is provided; omitted axes remain ``status="not_available"``. Forwards
    ``require_gate`` (default ``True``, invariant I6) and ``results_dir`` (when
    provided) unless overridden in that axis's kwargs. Never combines, weights, or
    ranks axes (invariant I8 / VF-10).
    """
    if not isinstance(require_gate, bool):
        raise TypeError(
            f"require_gate must be a bool, got {type(require_gate).__name__}"
        )
    for kw_name, kw_val in (
        ("move_kwargs", move_kwargs),
        ("meaning_kwargs", meaning_kwargs),
        ("register_kwargs", register_kwargs),
        ("grammar_kwargs", grammar_kwargs),
    ):
        if kw_val is not None and not isinstance(kw_val, Mapping):
            raise TypeError(
                f"{kw_name} must be a Mapping, got {type(kw_val).__name__}"
            )

    axis_entries: dict[str, AxisEntry] = {}

    if move_kwargs is not None:
        from service.move_check import move_axis_entry

        prepared = _prepare_axis_kwargs(
            "move_kwargs",
            move_kwargs,
            require_gate=require_gate,
            results_dir=results_dir,
        )
        axis_entries["Move preserved"] = move_axis_entry(candidate, **prepared)

    if meaning_kwargs is not None:
        from service.meaning_check import meaning_axis_entry

        prepared = _prepare_axis_kwargs(
            "meaning_kwargs",
            meaning_kwargs,
            require_gate=require_gate,
            results_dir=results_dir,
        )
        axis_entries["Meaning preserved"] = meaning_axis_entry(
            original, candidate, **prepared
        )

    if register_kwargs is not None:
        from service.register_fit_check import register_fit_axis_entry

        prepared = _prepare_axis_kwargs(
            "register_kwargs",
            register_kwargs,
            require_gate=require_gate,
            results_dir=results_dir,
        )
        axis_entries["Register fit"] = register_fit_axis_entry(**prepared)

    if grammar_kwargs is not None:
        from service.grammar_check import grammar_axis_entry

        prepared = _prepare_axis_kwargs(
            "grammar_kwargs",
            grammar_kwargs,
            require_gate=require_gate,
            results_dir=results_dir,
        )
        axis_entries["Grammar"] = grammar_axis_entry(candidate, **prepared)

    return build_panel(
        original,
        candidate,
        axis_entries=axis_entries if axis_entries else None,
    )
