"""D-192 Priority 3: offline source-coverage and omission check library.

Unwired in the live editor and ``service/live_analysis_server.py`` by design
(invariant I6: ``DEFAULT_SOURCE_COVERAGE_FLAG = "source_coverage"``, default
OFF; no registration in ``analysis.signals._REGISTRY``).

Offline only (invariant I9): top-level imports are restricted to the Python
standard library and local ``analysis.*`` / ``service.*`` modules. Optional
NumPy acceleration is imported lazily inside a helper with an exact pure-stdlib
fallback (``<= 1e-12`` cosine parity). Zero ``torch`` or ``transformers``
imports anywhere in this module.

Objective, non-directive observations only (invariant I8 + D-197): emits
descriptive coverage states and counts, never an aggregate quality, coherence,
or coverage score. All observation labels, method refs, and reasons are checked
with ``analysis.signals.lint_non_directive_label``.

Scale: pre-normalizes ``draft_units`` once in ``O(draft_units * dim)`` memory
and streams ``facts`` one by one using bounded ``O(top_k)`` candidate selection
per fact, never materializing the full ``facts x draft_units`` matrix.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import heapq
import itertools
import math
from typing import Any

from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LEVELS,
)
from analysis.numbers import check_consistency, extract_quantities
from analysis.signals import LAYERS, lint_non_directive_label
from service.normalize import l2_normalize
from service.source_items import SourceItem
from service.vectors import CrossLevelError

DEFAULT_SOURCE_COVERAGE_FLAG = "source_coverage"
DEFAULT_SOURCE_COVERAGE_ENABLED = False

LAYER_PROVISIONAL = "provisional"
LAYER_CONFIRMED = "confirmed"

METHOD_REF_SOURCE_COVERAGE = lint_non_directive_label("d192-source-coverage-nli")
METHOD_REF_RETRIEVAL_ONLY = lint_non_directive_label("d192-source-coverage-retrieval")

OBSERVATION_UNADDRESSED = lint_non_directive_label("unaddressed_source_item")
OBSERVATION_PARTIAL = lint_non_directive_label("partial_source_coverage")
OBSERVATION_ADDRESSED = lint_non_directive_label("addressed_source_item")

OBSERVATIONS = frozenset({
    OBSERVATION_UNADDRESSED,
    OBSERVATION_PARTIAL,
    OBSERVATION_ADDRESSED,
})

_NUMERIC_MISMATCH_REASON = lint_non_directive_label(
    "numeric value or unit differs between draft and source fact"
)


def _try_import_numpy() -> Any | None:
    """Lazily import numpy if installed; return None otherwise (I9)."""
    try:
        import numpy as np  # noqa: PLC0415

        return np
    except ImportError:
        return None


class _FrozenVector(Sequence[float]):
    """Immutable, hashable, Sequence-compatible wrapper around a read-only 1D float64 array."""

    __slots__ = ("_arr", "_tuple_cache")

    def __init__(self, arr: Any) -> None:
        object.__setattr__(self, "_arr", arr)
        object.__setattr__(self, "_tuple_cache", None)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("_FrozenVector is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("_FrozenVector is immutable")

    def to_tuple(self) -> tuple[float, ...]:
        cached = self._tuple_cache
        if cached is None:
            cached = tuple(self._arr.tolist())
            object.__setattr__(self, "_tuple_cache", cached)
        return cached

    def __len__(self) -> int:
        return int(self._arr.shape[0])

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return tuple(self._arr[index].tolist())
        return float(self._arr[index])

    def __iter__(self) -> Any:
        return iter(self._arr.tolist())

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any:
        if dtype is None and not copy:
            return self._arr
        np = _try_import_numpy()
        if np is None:
            return self.to_tuple()
        return np.array(self._arr, dtype=dtype, copy=bool(copy))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _FrozenVector):
            if self._arr.shape != other._arr.shape:
                return False
            np = _try_import_numpy()
            if np is not None:
                return bool(np.array_equal(self._arr, other._arr))
            return self.to_tuple() == other.to_tuple()
        if isinstance(other, tuple):
            return self.to_tuple() == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.to_tuple())

    def __repr__(self) -> str:
        return repr(self.to_tuple())


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_level(value: object) -> str:
    if not isinstance(value, str) or value not in LEVELS:
        raise ValueError(f"level must be one of {sorted(LEVELS)}")
    return value


def _require_unit_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
    fval = float(value)
    if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
    return fval


def _require_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int")
    return value


def _validate_vector_stdlib(name: str, values: object) -> tuple[float, ...]:
    """Pure-stdlib validation of a non-empty, finite, non-bool, non-zero-norm vector."""
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a non-empty sequence of finite numbers")
    if len(values) == 0:
        raise ValueError(f"{name} must not be empty")
    out: list[float] = []
    max_abs = 0.0
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} components must be finite non-bool numbers")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"{name} components must be finite")
        abs_v = abs(fval)
        if abs_v > max_abs:
            max_abs = abs_v
        out.append(fval)
    if max_abs == 0.0:
        raise ValueError(f"{name} must have non-zero norm")
    return tuple(out)


def _validate_vector(name: str, values: object) -> Sequence[float]:
    """Validate a non-empty, finite, non-bool, non-zero-norm numeric vector."""
    if isinstance(values, _FrozenVector):
        return values

    np = _try_import_numpy()
    if np is None:
        return _validate_vector_stdlib(name, values)

    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be a 1D non-empty sequence of finite numbers")
        if values.size == 0:
            raise ValueError(f"{name} must not be empty")
        if values.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{name} components must be finite non-bool numbers")
        arr = np.array(values, dtype=np.float64, copy=True)
    else:
        if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
            raise ValueError(f"{name} must be a non-empty sequence of finite numbers")
        if len(values) == 0:
            raise ValueError(f"{name} must not be empty")
        elem_types = set(map(type, values))
        if bool in elem_types or np.bool_ in elem_types:
            raise ValueError(f"{name} components must be finite non-bool numbers")
        if elem_types <= {float, int}:
            try:
                arr = np.array(values, dtype=np.float64)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name} components must be finite non-bool numbers"
                ) from exc
            if arr.ndim != 1:
                raise ValueError(f"{name} components must be finite non-bool numbers")
        else:
            try:
                raw = np.asarray(values)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name} components must be finite non-bool numbers"
                ) from exc
            if raw.ndim != 1 or raw.size == 0 or raw.dtype.kind not in ("i", "u", "f"):
                raise ValueError(f"{name} components must be finite non-bool numbers")
            arr = np.array(raw, dtype=np.float64, copy=True)

    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} components must be finite")
    if float(np.max(np.abs(arr))) == 0.0:
        raise ValueError(f"{name} must have non-zero norm")
    arr.flags.writeable = False
    return _FrozenVector(arr)


def _to_float64_1d(values: Sequence[float], *, np: Any) -> Any:
    """Return a 1D float64 NumPy view/array for a validated vector."""
    if isinstance(values, _FrozenVector):
        return values._arr
    return np.asarray(values, dtype=np.float64)


def _normalize_1d_numpy(vec: Any, *, np: Any) -> Any:
    """Overflow/underflow-safe float64 1D L2 normalization matching l2_normalize."""
    scale = float(np.max(np.abs(vec)))
    if scale == 0.0:
        raise ValueError("vector must have non-zero norm")
    scaled = vec / scale
    norm = float(np.linalg.norm(scaled))
    return scaled / norm


def _normalize_rows_numpy(mat: Any, *, np: Any) -> Any:
    """Overflow/underflow-safe float64 row L2 normalization matching l2_normalize."""
    scales = np.max(np.abs(mat), axis=1, keepdims=True)
    if bool(np.any(scales == 0.0)):
        raise ValueError("vector must have non-zero norm")
    scaled = mat / scales
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    return scaled / norms


def _normalize_vector(values: Sequence[float]) -> tuple[float, ...]:
    """Overflow/underflow-safe L2 normalization returning a tuple of floats."""
    np = _try_import_numpy()
    if np is not None:
        arr = _to_float64_1d(values, np=np)
        if arr.ndim != 1 or arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            return tuple(l2_normalize(values))
        return tuple(_normalize_1d_numpy(arr, np=np).tolist())
    return tuple(l2_normalize(values))


def _clamp_cosine(value: float) -> float:
    if value > 1.0:
        return 1.0
    if value < -1.0:
        return -1.0
    return value


@dataclass(frozen=True)
class SourceFact:
    fact_id: str
    text: str
    vector: tuple[float, ...]
    level: str = "sentence"
    category: str = "note"
    source_ref: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str("fact_id", self.fact_id)
        _require_nonempty_str("text", self.text)
        validated_vec = _validate_vector("vector", self.vector)
        object.__setattr__(self, "vector", validated_vec)
        _require_level(self.level)
        _require_nonempty_str("category", self.category)
        if not isinstance(self.source_ref, str):
            raise ValueError("source_ref must be a string")


def from_source_item(
    item: SourceItem,
    vector: Sequence[float],
    *,
    level: str = "sentence",
) -> SourceFact:
    """Adapt a Stage-2 ``service.source_items.SourceItem`` into a ``SourceFact``."""
    if not isinstance(item, SourceItem):
        raise TypeError(f"item must be a SourceItem, got {type(item).__name__}")
    validated_vec = _validate_vector("vector", vector)
    return SourceFact(
        fact_id=item.id,
        text=item.content,
        vector=validated_vec,
        level=level,
        category=item.type,
        source_ref=item.provenance.source,
    )


@dataclass(frozen=True)
class DraftUnit:
    node_id: str
    section_id: str
    text: str
    vector: tuple[float, ...]
    level: str = "sentence"

    def __post_init__(self) -> None:
        _require_nonempty_str("node_id", self.node_id)
        _require_nonempty_str("section_id", self.section_id)
        _require_nonempty_str("text", self.text)
        validated_vec = _validate_vector("vector", self.vector)
        object.__setattr__(self, "vector", validated_vec)
        _require_level(self.level)


@dataclass(frozen=True)
class CandidateMatch:
    node_id: str
    section_id: str
    text: str
    cosine_similarity: float
    entailment_prob: float | None = None
    entailment_verdict: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str("node_id", self.node_id)
        _require_nonempty_str("section_id", self.section_id)
        _require_nonempty_str("text", self.text)
        if isinstance(self.cosine_similarity, bool) or not isinstance(
            self.cosine_similarity, (int, float)
        ):
            raise ValueError("cosine_similarity must be a finite number in [-1.0, 1.0]")
        sim = float(self.cosine_similarity)
        if not math.isfinite(sim) or not -1.0 <= sim <= 1.0:
            raise ValueError("cosine_similarity must be a finite number in [-1.0, 1.0]")
        object.__setattr__(self, "cosine_similarity", sim)
        if self.entailment_prob is not None:
            prob = _require_unit_float("entailment_prob", self.entailment_prob)
            object.__setattr__(self, "entailment_prob", prob)
        if self.entailment_verdict is not None:
            _require_nonempty_str("entailment_verdict", self.entailment_verdict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "section_id": self.section_id,
            "text": self.text,
            "cosine_similarity": self.cosine_similarity,
            "entailment_prob": self.entailment_prob,
            "entailment_verdict": self.entailment_verdict,
        }


@dataclass(frozen=True)
class SourceCoverageItem:
    fact_id: str
    category: str
    source_ref: str
    fact_text: str
    observation: str
    top_matches: tuple[CandidateMatch, ...]
    best_similarity: float
    best_entailment: float | None
    confidence: float
    layer: str
    method_ref: str
    reason: str
    numeric_mismatches: tuple[dict[str, object], ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_str("fact_id", self.fact_id)
        _require_nonempty_str("category", self.category)
        if not isinstance(self.source_ref, str):
            raise ValueError("source_ref must be a string")
        _require_nonempty_str("fact_text", self.fact_text)
        if self.observation not in OBSERVATIONS:
            raise ValueError(f"observation must be one of {sorted(OBSERVATIONS)}")
        lint_non_directive_label(self.observation)
        lint_non_directive_label(self.method_ref)
        lint_non_directive_label(self.reason)
        if not isinstance(self.top_matches, tuple) or not all(
            isinstance(m, CandidateMatch) for m in self.top_matches
        ):
            raise TypeError("top_matches must be a tuple of CandidateMatch")
        if not isinstance(self.numeric_mismatches, tuple) or not all(
            isinstance(m, dict) for m in self.numeric_mismatches
        ):
            raise TypeError("numeric_mismatches must be a tuple of dict")
        for mismatch in self.numeric_mismatches:
            m_reason = mismatch.get("reason")
            if isinstance(m_reason, str) and m_reason.strip():
                lint_non_directive_label(m_reason)
        if isinstance(self.best_similarity, bool) or not isinstance(
            self.best_similarity, (int, float)
        ):
            raise ValueError("best_similarity must be a finite number in [-1.0, 1.0]")
        best_sim = float(self.best_similarity)
        if not math.isfinite(best_sim) or not -1.0 <= best_sim <= 1.0:
            raise ValueError("best_similarity must be a finite number in [-1.0, 1.0]")
        object.__setattr__(self, "best_similarity", best_sim)
        if self.best_entailment is not None:
            best_ent = _require_unit_float("best_entailment", self.best_entailment)
            object.__setattr__(self, "best_entailment", best_ent)
        conf = _require_unit_float("confidence", self.confidence)
        object.__setattr__(self, "confidence", conf)
        if self.layer not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}, got {self.layer!r}")

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable payload for downstream Stage-2 review/overlay."""
        return {
            "fact_id": self.fact_id,
            "category": self.category,
            "source_ref": self.source_ref,
            "fact_text": self.fact_text,
            "observation": self.observation,
            "top_matches": [m.to_dict() for m in self.top_matches],
            "best_similarity": self.best_similarity,
            "best_entailment": self.best_entailment,
            "confidence": self.confidence,
            "layer": self.layer,
            "method_ref": self.method_ref,
            "reason": self.reason,
            "numeric_mismatches": [dict(m) for m in self.numeric_mismatches],
        }

    def to_dict(self) -> dict[str, Any]:
        """Alias for ``to_payload`` for serialization compatibility."""
        return self.to_payload()


@dataclass(frozen=True)
class SourceCoverageReport:
    items: tuple[SourceCoverageItem, ...]
    unaddressed: tuple[SourceCoverageItem, ...]
    total_facts: int
    total_draft_units: int
    unaddressed_count: int
    partial_count: int
    addressed_count: int
    top_k: int
    similarity_threshold: float
    entailment_threshold: float | None
    layer: str
    method_ref: str

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple) or not all(
            isinstance(i, SourceCoverageItem) for i in self.items
        ):
            raise TypeError("items must be a tuple of SourceCoverageItem")
        if not isinstance(self.unaddressed, tuple) or not all(
            isinstance(i, SourceCoverageItem) for i in self.unaddressed
        ):
            raise TypeError("unaddressed must be a tuple of SourceCoverageItem")
        _require_positive_int("top_k", self.top_k)
        _require_unit_float("similarity_threshold", self.similarity_threshold)
        if self.entailment_threshold is not None:
            _require_unit_float("entailment_threshold", self.entailment_threshold)
        if self.layer not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}, got {self.layer!r}")
        lint_non_directive_label(self.method_ref)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a counts-only JSON-serializable summary with zero raw text."""
        return {
            "total_facts": self.total_facts,
            "total_draft_units": self.total_draft_units,
            "unaddressed_count": self.unaddressed_count,
            "partial_count": self.partial_count,
            "addressed_count": self.addressed_count,
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "entailment_threshold": self.entailment_threshold,
            "layer": self.layer,
            "method_ref": self.method_ref,
        }


def _top_k_matches_stdlib(
    norm_query: tuple[float, ...],
    draft_units: Sequence[DraftUnit],
    norm_drafts: Sequence[tuple[float, ...]],
    top_k: int,
) -> tuple[CandidateMatch, ...]:
    """Pure-stdlib top-k cosine retrieval with deterministic (-sim, node_id) order."""
    if not draft_units:
        return ()
    scored = (
        (
            -_clamp_cosine(math.fsum(q * d for q, d in zip(norm_query, unit_vec))),
            unit.node_id,
            idx,
        )
        for idx, (unit, unit_vec) in enumerate(zip(draft_units, norm_drafts))
    )
    best = heapq.nsmallest(min(top_k, len(draft_units)), scored)
    return tuple(
        CandidateMatch(
            node_id=draft_units[idx].node_id,
            section_id=draft_units[idx].section_id,
            text=draft_units[idx].text,
            cosine_similarity=-neg_sim,
        )
        for neg_sim, _node_id, idx in best
    )


def _top_k_matches_numpy(
    norm_query: Any,
    draft_units: Sequence[DraftUnit],
    draft_matrix: Any,
    top_k: int,
    *,
    np: Any,
) -> tuple[CandidateMatch, ...]:
    """Lazy-NumPy top-k cosine retrieval with deterministic (-sim, node_id) order."""
    if not draft_units:
        return ()
    q_arr = np.asarray(norm_query, dtype=np.float64)
    raw_sims = draft_matrix @ q_arr
    clamped = np.clip(raw_sims, -1.0, 1.0).tolist()
    scored = (
        (-sim, draft_units[idx].node_id, idx)
        for idx, sim in enumerate(clamped)
    )
    best = heapq.nsmallest(min(top_k, len(draft_units)), scored)
    return tuple(
        CandidateMatch(
            node_id=draft_units[idx].node_id,
            section_id=draft_units[idx].section_id,
            text=draft_units[idx].text,
            cosine_similarity=-neg_sim,
        )
        for neg_sim, _node_id, idx in best
    )


def _extract_entailment(raw: object) -> tuple[float, str | None]:
    """Normalize an entailment_fn return value into (prob_in_0_1, optional_verdict)."""
    if isinstance(raw, EntailmentResult):
        prob = 0.0 if raw.label == LABEL_CONTRADICTS else float(raw.entailment_prob)
        return (_require_unit_float("entailment_prob", prob), raw.label)
    if isinstance(raw, bool):
        raise ValueError("entailment_fn must not return bool")
    if isinstance(raw, (int, float)):
        return (_require_unit_float("entailment_fn return", raw), None)
    raise TypeError(
        f"entailment_fn must return EntailmentResult or float, got {type(raw).__name__}"
    )


def _classify_retrieval(
    best_similarity: float,
    similarity_threshold: float,
    partial_similarity_threshold: float,
) -> tuple[str, float, str]:
    clamped = max(0.0, min(1.0, best_similarity))
    if best_similarity >= similarity_threshold:
        return (
            OBSERVATION_ADDRESSED,
            clamped,
            f"highest cosine similarity {best_similarity:.3f} meets threshold {similarity_threshold:.3f}",
        )
    if best_similarity >= partial_similarity_threshold:
        return (
            OBSERVATION_PARTIAL,
            clamped,
            (
                f"highest cosine similarity {best_similarity:.3f} falls in partial band "
                f"[{partial_similarity_threshold:.3f}, {similarity_threshold:.3f})"
            ),
        )
    return (
        OBSERVATION_UNADDRESSED,
        1.0 - clamped,
        (
            f"highest cosine similarity {best_similarity:.3f} below partial threshold "
            f"{partial_similarity_threshold:.3f}"
        ),
    )


def _classify_entailment(
    best_entailment: float,
    entailment_threshold: float,
    partial_entailment_threshold: float,
) -> tuple[str, float, str]:
    if best_entailment >= entailment_threshold:
        return (
            OBSERVATION_ADDRESSED,
            best_entailment,
            f"highest entailment probability {best_entailment:.3f} meets threshold {entailment_threshold:.3f}",
        )
    if best_entailment >= partial_entailment_threshold:
        return (
            OBSERVATION_PARTIAL,
            best_entailment,
            (
                f"highest entailment probability {best_entailment:.3f} falls in partial band "
                f"[{partial_entailment_threshold:.3f}, {entailment_threshold:.3f})"
            ),
        )
    return (
        OBSERVATION_UNADDRESSED,
        1.0 - best_entailment,
        (
            f"highest entailment probability {best_entailment:.3f} below partial threshold "
            f"{partial_entailment_threshold:.3f}"
        ),
    )


def _detect_numeric_mismatches(
    best_match: CandidateMatch,
    fact: SourceFact,
) -> tuple[dict[str, object], ...]:
    """Compare quantities/units between a matched draft sentence and source fact (SP-04)."""
    fact_quantities = extract_quantities(fact.text)
    if not fact_quantities:
        return ()
    report = check_consistency(best_match.text, [fact.text])
    if not report.unsupported:
        return ()
    mismatches: list[dict[str, object]] = []
    for claim_qty in report.unsupported:
        src_qty = next(
            (q for q in fact_quantities if q.dimension == claim_qty.dimension),
            fact_quantities[0],
        )
        mismatches.append(
            {
                "claim_quantity": claim_qty.text,
                "source_quantity": src_qty.text,
                "reason": _NUMERIC_MISMATCH_REASON,
                "draft_node_id": best_match.node_id,
            }
        )
    return tuple(mismatches)


def _apply_sp04_numeric_check(
    obs: str,
    reason: str,
    final_matches: tuple[CandidateMatch, ...],
    fact: SourceFact,
    *,
    use_entailment: bool,
) -> tuple[str, str, tuple[dict[str, object], ...]]:
    """Run SP-04 numeric diff on the top matched draft unit and downgrade addressed -> partial."""
    if not final_matches or obs not in (OBSERVATION_ADDRESSED, OBSERVATION_PARTIAL):
        return (obs, reason, ())
    if use_entailment:
        best_match = max(
            final_matches,
            key=lambda m: m.entailment_prob if m.entailment_prob is not None else -1.0,
        )
    else:
        best_match = final_matches[0]
    mismatches = _detect_numeric_mismatches(best_match, fact)
    if not mismatches:
        return (obs, reason, ())
    downgraded = OBSERVATION_PARTIAL if obs == OBSERVATION_ADDRESSED else obs
    return (downgraded, _NUMERIC_MISMATCH_REASON, mismatches)


def check_source_coverage(
    facts: Iterable[SourceFact],
    draft_units: Sequence[DraftUnit],
    *,
    top_k: int = 3,
    similarity_threshold: float = 0.55,
    partial_similarity_threshold: float = 0.35,
    entailment_fn: Callable[[str, str], EntailmentResult | float] | None = None,
    entailment_threshold: float = 0.60,
    partial_entailment_threshold: float = 0.35,
    max_facts: int | None = None,
) -> SourceCoverageReport:
    """Check source-fact coverage against draft units at a single granularity level.

    Performs same-level top-k cosine retrieval followed by optional directional
    NLI entailment (``entailment_fn(draft_sentence, input_fact)``).
    """
    top_k = _require_positive_int("top_k", top_k)
    sim_thr = _require_unit_float("similarity_threshold", similarity_threshold)
    part_sim_thr = _require_unit_float(
        "partial_similarity_threshold", partial_similarity_threshold
    )
    if part_sim_thr > sim_thr:
        raise ValueError(
            "partial_similarity_threshold must be <= similarity_threshold"
        )
    ent_thr = _require_unit_float("entailment_threshold", entailment_threshold)
    part_ent_thr = _require_unit_float(
        "partial_entailment_threshold", partial_entailment_threshold
    )
    if part_ent_thr > ent_thr:
        raise ValueError(
            "partial_entailment_threshold must be <= entailment_threshold"
        )
    if entailment_fn is not None and not callable(entailment_fn):
        raise TypeError("entailment_fn must be callable or None")
    if max_facts is not None:
        max_facts = _require_positive_int("max_facts", max_facts)

    # Validate draft_units once; defer normalization to a single vectorized pass
    # when NumPy is available, or pure-stdlib normalization otherwise.
    validated_drafts: list[DraftUnit] = []
    seen_node_ids: set[str] = set()
    expected_level: str | None = None
    expected_dim: int | None = None

    for unit in draft_units:
        if not isinstance(unit, DraftUnit):
            raise TypeError(f"draft_units must contain DraftUnit, got {type(unit).__name__}")
        if unit.node_id in seen_node_ids:
            raise ValueError(f"duplicate draft node_id: {unit.node_id!r}")
        seen_node_ids.add(unit.node_id)
        if expected_level is None:
            expected_level = unit.level
        elif unit.level != expected_level:
            raise CrossLevelError(
                f"Cannot compare draft unit level {unit.level!r} with {expected_level!r}"
            )
        dim = len(unit.vector)
        if expected_dim is None:
            expected_dim = dim
        elif dim != expected_dim:
            raise ValueError(
                f"draft unit {unit.node_id!r} vector dimension {dim} != {expected_dim}"
            )
        validated_drafts.append(unit)

    np = _try_import_numpy() if validated_drafts else None
    draft_matrix: Any = None
    norm_drafts: list[tuple[float, ...]] = []
    if validated_drafts:
        if np is not None:
            raw_matrix = np.stack(
                [_to_float64_1d(u.vector, np=np) for u in validated_drafts]
            )
            draft_matrix = _normalize_rows_numpy(raw_matrix, np=np)
        else:
            norm_drafts = [_normalize_vector(u.vector) for u in validated_drafts]

    use_entailment = entailment_fn is not None
    report_layer = LAYER_CONFIRMED if use_entailment else LAYER_PROVISIONAL
    report_method_ref = (
        METHOD_REF_SOURCE_COVERAGE if use_entailment else METHOD_REF_RETRIEVAL_ONLY
    )

    items: list[SourceCoverageItem] = []
    unaddressed_items: list[SourceCoverageItem] = []
    seen_fact_ids: set[str] = set()
    unaddressed_count = 0
    partial_count = 0
    addressed_count = 0

    score_batch = getattr(entailment_fn, "score_batch", None) if entailment_fn is not None else None
    fact_stream = itertools.islice(facts, max_facts) if max_facts is not None else facts

    if entailment_fn is not None and callable(score_batch):
        staged: list[tuple[SourceFact, tuple[CandidateMatch, ...]]] = []
        batch_pairs: list[tuple[str, str]] = []
        for fact in fact_stream:
            if not isinstance(fact, SourceFact):
                raise TypeError(f"facts must contain SourceFact, got {type(fact).__name__}")
            if fact.fact_id in seen_fact_ids:
                raise ValueError(f"duplicate fact_id: {fact.fact_id!r}")
            seen_fact_ids.add(fact.fact_id)

            if expected_level is None:
                expected_level = fact.level
            elif fact.level != expected_level:
                raise CrossLevelError(
                    f"Cannot compare source fact level {fact.level!r} with {expected_level!r}"
                )
            dim = len(fact.vector)
            if expected_dim is None:
                expected_dim = dim
            elif dim != expected_dim:
                raise ValueError(
                    f"source fact {fact.fact_id!r} vector dimension {dim} != {expected_dim}"
                )

            if not validated_drafts:
                staged.append((fact, ()))
            else:
                if draft_matrix is not None:
                    norm_query_arr = _normalize_1d_numpy(
                        _to_float64_1d(fact.vector, np=np), np=np
                    )
                    matches = _top_k_matches_numpy(
                        norm_query_arr, validated_drafts, draft_matrix, top_k, np=np
                    )
                else:
                    norm_query = _normalize_vector(fact.vector)
                    matches = _top_k_matches_stdlib(
                        norm_query, validated_drafts, norm_drafts, top_k
                    )
                staged.append((fact, matches))
                for match in matches:
                    # Directional NLI: premise = draft sentence, hypothesis = input fact.
                    batch_pairs.append((match.text, fact.text))

        batch_raw = score_batch(batch_pairs) if batch_pairs else []
        if len(batch_raw) != len(batch_pairs):
            raise ValueError(
                f"entailment_fn.score_batch returned {len(batch_raw)} results for {len(batch_pairs)} pairs"
            )

        offset = 0
        for fact, matches in staged:
            if not matches:
                item = SourceCoverageItem(
                    fact_id=fact.fact_id,
                    category=fact.category,
                    source_ref=fact.source_ref,
                    fact_text=fact.text,
                    observation=OBSERVATION_UNADDRESSED,
                    top_matches=(),
                    best_similarity=0.0,
                    best_entailment=None,
                    confidence=1.0,
                    layer=report_layer,
                    method_ref=report_method_ref,
                    reason="no draft units available for comparison",
                )
            else:
                best_sim = matches[0].cosine_similarity
                enriched: list[CandidateMatch] = []
                for match in matches:
                    prob, verdict = _extract_entailment(batch_raw[offset])
                    offset += 1
                    enriched.append(
                        CandidateMatch(
                            node_id=match.node_id,
                            section_id=match.section_id,
                            text=match.text,
                            cosine_similarity=match.cosine_similarity,
                            entailment_prob=prob,
                            entailment_verdict=verdict,
                        )
                    )
                final_matches = tuple(enriched)
                best_ent = max(m.entailment_prob for m in final_matches if m.entailment_prob is not None)
                obs, conf, reason = _classify_entailment(
                    best_ent, ent_thr, part_ent_thr
                )
                obs, reason, num_mismatches = _apply_sp04_numeric_check(
                    obs, reason, final_matches, fact, use_entailment=True
                )
                item = SourceCoverageItem(
                    fact_id=fact.fact_id,
                    category=fact.category,
                    source_ref=fact.source_ref,
                    fact_text=fact.text,
                    observation=obs,
                    top_matches=final_matches,
                    best_similarity=best_sim,
                    best_entailment=best_ent,
                    confidence=conf,
                    layer=report_layer,
                    method_ref=report_method_ref,
                    reason=reason,
                    numeric_mismatches=num_mismatches,
                )

            items.append(item)
            if item.observation == OBSERVATION_UNADDRESSED:
                unaddressed_count += 1
                unaddressed_items.append(item)
            elif item.observation == OBSERVATION_PARTIAL:
                partial_count += 1
            else:
                addressed_count += 1
    else:
        for fact in fact_stream:
            if not isinstance(fact, SourceFact):
                raise TypeError(f"facts must contain SourceFact, got {type(fact).__name__}")
            if fact.fact_id in seen_fact_ids:
                raise ValueError(f"duplicate fact_id: {fact.fact_id!r}")
            seen_fact_ids.add(fact.fact_id)

            if expected_level is None:
                expected_level = fact.level
            elif fact.level != expected_level:
                raise CrossLevelError(
                    f"Cannot compare source fact level {fact.level!r} with {expected_level!r}"
                )
            dim = len(fact.vector)
            if expected_dim is None:
                expected_dim = dim
            elif dim != expected_dim:
                raise ValueError(
                    f"source fact {fact.fact_id!r} vector dimension {dim} != {expected_dim}"
                )

            if not validated_drafts:
                item = SourceCoverageItem(
                    fact_id=fact.fact_id,
                    category=fact.category,
                    source_ref=fact.source_ref,
                    fact_text=fact.text,
                    observation=OBSERVATION_UNADDRESSED,
                    top_matches=(),
                    best_similarity=0.0,
                    best_entailment=None,
                    confidence=1.0,
                    layer=report_layer,
                    method_ref=report_method_ref,
                    reason="no draft units available for comparison",
                )
            else:
                if draft_matrix is not None:
                    norm_query_arr = _normalize_1d_numpy(
                        _to_float64_1d(fact.vector, np=np), np=np
                    )
                    matches = _top_k_matches_numpy(
                        norm_query_arr, validated_drafts, draft_matrix, top_k, np=np
                    )
                else:
                    norm_query = _normalize_vector(fact.vector)
                    matches = _top_k_matches_stdlib(
                        norm_query, validated_drafts, norm_drafts, top_k
                    )
                best_sim = matches[0].cosine_similarity

                if entailment_fn is not None:
                    enriched: list[CandidateMatch] = []
                    for match in matches:
                        # Directional NLI: premise = draft sentence, hypothesis = input fact.
                        prob, verdict = _extract_entailment(
                            entailment_fn(match.text, fact.text)
                        )
                        enriched.append(
                            CandidateMatch(
                                node_id=match.node_id,
                                section_id=match.section_id,
                                text=match.text,
                                cosine_similarity=match.cosine_similarity,
                                entailment_prob=prob,
                                entailment_verdict=verdict,
                            )
                        )
                    final_matches = tuple(enriched)
                    best_ent = max(m.entailment_prob for m in final_matches if m.entailment_prob is not None)
                    obs, conf, reason = _classify_entailment(
                        best_ent, ent_thr, part_ent_thr
                    )
                else:
                    final_matches = matches
                    best_ent = None
                    obs, conf, reason = _classify_retrieval(
                        best_sim, sim_thr, part_sim_thr
                    )

                obs, reason, num_mismatches = _apply_sp04_numeric_check(
                    obs, reason, final_matches, fact, use_entailment=use_entailment
                )
                item = SourceCoverageItem(
                    fact_id=fact.fact_id,
                    category=fact.category,
                    source_ref=fact.source_ref,
                    fact_text=fact.text,
                    observation=obs,
                    top_matches=final_matches,
                    best_similarity=best_sim,
                    best_entailment=best_ent,
                    confidence=conf,
                    layer=report_layer,
                    method_ref=report_method_ref,
                    reason=reason,
                    numeric_mismatches=num_mismatches,
                )

            items.append(item)
            if item.observation == OBSERVATION_UNADDRESSED:
                unaddressed_count += 1
                unaddressed_items.append(item)
            elif item.observation == OBSERVATION_PARTIAL:
                partial_count += 1
            else:
                addressed_count += 1

    return SourceCoverageReport(
        items=tuple(items),
        unaddressed=tuple(unaddressed_items),
        total_facts=len(items),
        total_draft_units=len(validated_drafts),
        unaddressed_count=unaddressed_count,
        partial_count=partial_count,
        addressed_count=addressed_count,
        top_k=top_k,
        similarity_threshold=sim_thr,
        entailment_threshold=ent_thr if use_entailment else None,
        layer=report_layer,
        method_ref=report_method_ref,
    )
