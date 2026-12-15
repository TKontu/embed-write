"""Grammar-correction verification axis (VF-05).

Deterministic, stdlib-only grammar-correction check over an injected local
grammar-correction callable, reporting whether a candidate required
corrections, the corrected text, and structured character-span edits
(:class:`GrammarEdit`), and emitting :class:`service.verify_panel.AxisEntry`
objects directly compatible with :class:`service.verify_panel.VerificationPanel`
(VF-07).

Invariants enforced:

- **I5 (expert decides):** grammar findings are reported per candidate and
  never auto-applied or turned into a pass/fail gate.
- **I6 (gated capabilities default off):** :func:`grammar_axis_entry` requires
  ``experiments/results/G-02.md`` to read ``passed`` by default
  (``require_gate=True``), returning ``status="not_available"`` without
  invoking ``corrector_fn`` otherwise.
- **I8 (no aggregate score):** reports only the ``"Grammar"`` axis; zero
  combined or composite quality fields (VF-10 lint clean).
- **I9 (local-only):** stdlib plus local modules, zero network calls.

Connections and scale:
    Consumes ``DEFAULT_RESULTS_DIR`` and ``gate_passed``
    (``analysis/signal_gates.py``, SF-04) and ``AxisEntry`` /
    ``ARCHITECTURE_ANCHOR`` (``service/verify_panel.py``, VF-07). Unwired in
    live proposal UI and default ``build_panel(original, candidate)`` by design
    until ``UX-01``/``UX-02`` UI wiring and gate ``G-02`` pass. Single-candidate
    evaluation with zero corpus loops.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from service.verify_panel import ARCHITECTURE_ANCHOR, AxisEntry

__all__ = [
    "G02_GATE",
    "GRAMMAR_AXIS",
    "IMPLEMENTATION",
    "METHOD_LINK",
    "GrammarCheckResult",
    "GrammarEdit",
    "check_grammar",
    "derive_edits",
    "grammar_axis_entry",
]

G02_GATE = "G-02"
GRAMMAR_AXIS = "Grammar"
IMPLEMENTATION = "service/grammar_check.py"
METHOD_LINK = ARCHITECTURE_ANCHOR

_MISSING_CORRECTOR_NOTE = "grammar-correction model not provided; cannot check grammar"
_OK_NOTE = (
    "grammar-correction model findings; reported only, never auto-applied or judged (I5)"
)


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty, non-whitespace string")
    return value


def _require_int_not_bool(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class GrammarEdit:
    """One character-span edit between a candidate and its grammar-corrected text."""

    start: int
    end: int
    original: str
    replacement: str
    rule: str = ""

    def __post_init__(self) -> None:
        _require_int_not_bool("start", self.start)
        _require_int_not_bool("end", self.end)
        if self.start < 0 or self.start > self.end:
            raise ValueError(
                f"invalid edit span [{self.start}:{self.end}]: must satisfy 0 <= start <= end"
            )
        for field_name, field_value in (
            ("original", self.original),
            ("replacement", self.replacement),
            ("rule", self.rule),
        ):
            if not isinstance(field_value, str):
                raise TypeError(
                    f"{field_name} must be a str, got {type(field_value).__name__}"
                )
        if len(self.original) != self.end - self.start:
            raise ValueError(
                f"original length ({len(self.original)}) must match span width "
                f"({self.end - self.start})"
            )
        if self.original == self.replacement:
            raise ValueError("no-op edit refused: original and replacement must differ")

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start,
            "end": self.end,
            "original": self.original,
            "replacement": self.replacement,
            "rule": self.rule,
        }


@dataclass(frozen=True)
class GrammarCheckResult:
    """Grammar-correction outcome for a single candidate passage."""

    candidate: str
    corrected: str
    clean: bool
    edits: tuple[GrammarEdit, ...]
    edit_count: int
    model_id: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "clean": self.clean,
            "edit_count": self.edit_count,
            "corrected": self.corrected,
            "edits": [edit.to_dict() for edit in self.edits],
            "model_id": self.model_id,
        }


def derive_edits(candidate: str, corrected: str) -> tuple[GrammarEdit, ...]:
    """Derive deterministic, non-overlapping character-span edits from ``candidate`` to ``corrected``."""
    if not isinstance(candidate, str):
        raise TypeError(f"candidate must be a str, got {type(candidate).__name__}")
    if not isinstance(corrected, str):
        raise TypeError(f"corrected must be a str, got {type(corrected).__name__}")

    matcher = difflib.SequenceMatcher(a=candidate, b=corrected, autojunk=False)
    edits: list[GrammarEdit] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        edits.append(
            GrammarEdit(
                start=i1,
                end=i2,
                original=candidate[i1:i2],
                replacement=corrected[j1:j2],
            )
        )
    return tuple(edits)


def _validate_explicit_edits(
    candidate: str,
    edits_seq: object,
) -> tuple[GrammarEdit, ...]:
    if isinstance(edits_seq, (str, bytes)) or not isinstance(edits_seq, Sequence):
        raise TypeError(
            f"edits must be a sequence of GrammarEdit, got {type(edits_seq).__name__}"
        )

    validated: list[GrammarEdit] = []
    candidate_len = len(candidate)
    for item in edits_seq:
        if not isinstance(item, GrammarEdit):
            raise TypeError(
                f"each edit must be a GrammarEdit, got {type(item).__name__}"
            )
        if item.end > candidate_len:
            raise ValueError(
                f"edit span [{item.start}:{item.end}] exceeds candidate length {candidate_len}"
            )
        if candidate[item.start : item.end] != item.original:
            raise ValueError(
                f"edit original {item.original!r} does not match candidate[{item.start}:{item.end}] "
                f"({candidate[item.start : item.end]!r})"
            )
        validated.append(item)

    ordered = sorted(validated, key=lambda e: (e.start, e.end))
    for prev, curr in zip(ordered, ordered[1:]):
        if curr.start < prev.end or (
            prev.start == prev.end == curr.start == curr.end
        ):
            raise ValueError(
                f"overlapping GrammarEdit spans: [{prev.start}:{prev.end}] and "
                f"[{curr.start}:{curr.end}]"
            )
    return tuple(ordered)


def check_grammar(
    candidate: str,
    *,
    corrector_fn: Callable[[str], str | tuple[str, Sequence[GrammarEdit]]],
    model_id: str = "",
) -> GrammarCheckResult:
    """Run ``corrector_fn`` on ``candidate`` and return structured grammar findings."""
    _require_nonempty_str("candidate", candidate)
    if not callable(corrector_fn):
        raise TypeError("corrector_fn must be callable")
    if not isinstance(model_id, str):
        raise TypeError(f"model_id must be a str, got {type(model_id).__name__}")

    raw = corrector_fn(candidate)
    if isinstance(raw, str):
        corrected = raw
        edits = derive_edits(candidate, corrected)
    elif isinstance(raw, tuple) and len(raw) == 2:
        corrected_text, edits_seq = raw
        if not isinstance(corrected_text, str):
            raise TypeError(
                f"corrected text must be a str, got {type(corrected_text).__name__}"
            )
        corrected = corrected_text
        edits = _validate_explicit_edits(candidate, edits_seq)
    else:
        raise TypeError(
            "corrector_fn must return str or (str, Sequence[GrammarEdit])"
        )

    clean = corrected == candidate and len(edits) == 0
    return GrammarCheckResult(
        candidate=candidate,
        corrected=corrected,
        clean=clean,
        edits=edits,
        edit_count=len(edits),
        model_id=model_id,
    )


def grammar_axis_entry(
    candidate: str,
    *,
    corrector_fn: Callable[[str], str | tuple[str, Sequence[GrammarEdit]]] | None,
    model_id: str = "",
    results_dir: Path = DEFAULT_RESULTS_DIR,
    require_gate: bool = True,
) -> AxisEntry:
    """Build the G-02-gated ``Grammar`` :class:`AxisEntry` for one candidate."""
    if not isinstance(require_gate, bool):
        raise TypeError(
            f"require_gate must be a bool, got {type(require_gate).__name__}"
        )

    if require_gate and not gate_passed(Path(results_dir) / f"{G02_GATE}.md"):
        return AxisEntry(
            axis=GRAMMAR_AXIS,
            status="not_available",
            value=None,
            confidence=None,
            method_link=METHOD_LINK,
            implementation=IMPLEMENTATION,
            note=f"gate {G02_GATE} not passed (I6)",
        )

    if corrector_fn is None:
        return AxisEntry(
            axis=GRAMMAR_AXIS,
            status="not_available",
            value=None,
            confidence=None,
            method_link=METHOD_LINK,
            implementation=IMPLEMENTATION,
            note=_MISSING_CORRECTOR_NOTE,
        )

    result = check_grammar(candidate, corrector_fn=corrector_fn, model_id=model_id)
    return AxisEntry(
        axis=GRAMMAR_AXIS,
        status="ok",
        value=result.to_dict(),
        confidence="model-correction",
        method_link=METHOD_LINK,
        implementation=IMPLEMENTATION,
        note=_OK_NOTE,
    )
