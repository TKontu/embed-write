"""EX-01 / EX-02 same-level exemplar index and nearest-neighbour retrieval.

Unwired by design in live proposal flow until G-03 / ``generation/propose.py``
retrieval wiring. Indexes corpus passages by ``(genre, section_type, move)`` and
retrieves the nearest same-level passages by exact cosine similarity, strictly
excluding ``current_document_id`` and optionally enforcing EX-03's
``max_per_document`` diversity cap.

Zero-norm passage and query vectors are rejected with ``ValueError`` (matching
``service.vectors.cosine`` and ``analysis.retrieval``). Cross-level comparisons
raise ``CrossLevelError`` (invariant I2).

Scale: bucketed lookup scans only the target ``(genre, section_type, move)``
bucket in a single pass; time O(B * d + B log B) where B is bucket size and d
is vector dimension. Untested 100k-passage memory bound is a residual.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math

from generation.exemplars import Exemplar
from service.vectors import CrossLevelError

__all__ = [
    "CrossLevelError",
    "ExemplarIndex",
    "IndexedPassage",
    "RetrievedExemplar",
]


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_and_normalize(
    name: str, vector: object
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a non-empty numeric sequence")
    if len(vector) == 0:
        raise ValueError(f"{name} must be non-empty")
    raw: list[float] = []
    scale = 0.0
    for component in vector:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise ValueError(f"{name} components must be finite numbers (not bool)")
        val = float(component)
        if not math.isfinite(val):
            raise ValueError(f"{name} components must be finite")
        raw.append(val)
        abs_val = abs(val)
        if abs_val > scale:
            scale = abs_val
    if scale == 0.0:
        raise ValueError(f"{name} must be non-zero")
    norm = math.sqrt(math.fsum((val / scale) ** 2 for val in raw))
    unit = tuple((val / scale) / norm for val in raw)
    return tuple(raw), unit


@dataclass(frozen=True)
class IndexedPassage:
    """A corpus passage indexed by (genre, section_type, move) with its embedding."""

    id: str
    document_id: str
    genre: str
    section_type: str
    move: str
    level: str
    text: str
    vector: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str("id", self.id)
        _require_non_empty_str("document_id", self.document_id)
        _require_non_empty_str("genre", self.genre)
        _require_non_empty_str("section_type", self.section_type)
        _require_non_empty_str("move", self.move)
        _require_non_empty_str("level", self.level)
        if not isinstance(self.text, str):
            raise ValueError("text must be a string")
        values, _ = _validate_and_normalize("vector", self.vector)
        object.__setattr__(self, "vector", values)


@dataclass(frozen=True)
class RetrievedExemplar:
    """A retrieved passage paired with its exact cosine similarity."""

    passage: IndexedPassage
    similarity: float

    def to_exemplar(self) -> Exemplar:
        """Convert to ``generation.exemplars.Exemplar``."""
        return Exemplar(
            id=self.passage.id,
            document_id=self.passage.document_id,
            section_type=self.passage.section_type,
            move=self.passage.move,
            text=self.passage.text,
        )


class ExemplarIndex:
    """Bucketed same-level exemplar index keyed by ``(genre, section_type, move)``."""

    def __init__(self) -> None:
        self._buckets: dict[
            tuple[str, str, str], list[tuple[IndexedPassage, tuple[float, ...]]]
        ] = {}
        self._seen_ids: set[str] = set()
        self._dimension: int | None = None
        self._count: int = 0

    @classmethod
    def from_passages(cls, passages: Iterable[IndexedPassage]) -> ExemplarIndex:
        """Stream passages into a new index, validating IDs and vector dimensions."""
        index = cls()
        for passage in passages:
            index.add(passage)
        return index

    @property
    def dimension(self) -> int | None:
        """Vector dimension of indexed passages, or ``None`` if empty."""
        return self._dimension

    def __len__(self) -> int:
        return self._count

    def add(self, passage: IndexedPassage) -> None:
        """Add one ``IndexedPassage`` under ``(genre, section_type, move)``."""
        if not isinstance(passage, IndexedPassage):
            raise TypeError("passage must be an IndexedPassage")
        if passage.id in self._seen_ids:
            raise ValueError(f"duplicate passage id: {passage.id!r}")
        dim = len(passage.vector)
        if self._dimension is not None and dim != self._dimension:
            raise ValueError(
                f"vector dimension mismatch: expected {self._dimension}, got {dim}"
            )
        _, unit = _validate_and_normalize("vector", passage.vector)
        if self._dimension is None:
            self._dimension = dim
        key = (passage.genre, passage.section_type, passage.move)
        self._buckets.setdefault(key, []).append((passage, unit))
        self._seen_ids.add(passage.id)
        self._count += 1

    def count(
        self,
        genre: str | None = None,
        section_type: str | None = None,
        move: str | None = None,
    ) -> int:
        """Return the number of indexed passages matching optional key filters."""
        if genre is None and section_type is None and move is None:
            return self._count
        total = 0
        for (b_genre, b_section, b_move), entries in self._buckets.items():
            if genre is not None and b_genre != genre:
                continue
            if section_type is not None and b_section != section_type:
                continue
            if move is not None and b_move != move:
                continue
            total += len(entries)
        return total

    def buckets(self) -> tuple[tuple[str, str, str], ...]:
        """Return sorted ``(genre, section_type, move)`` bucket keys."""
        return tuple(sorted(self._buckets.keys()))

    def retrieve(
        self,
        *,
        genre: str,
        section_type: str,
        move: str,
        query_vector: Sequence[float],
        query_level: str,
        current_document_id: str,
        limit: int = 5,
        max_per_document: int | None = None,
        min_similarity: float = -1.0,
    ) -> tuple[RetrievedExemplar, ...]:
        """Retrieve nearest same-level passages in ``(genre, section_type, move)``.

        Strictly excludes ``current_document_id``, enforces invariant I2 across
        every entry in the target bucket, ranks descending by cosine similarity
        with deterministic ``passage.id`` tie-breaking, and optionally caps
        selections per document (EX-03).
        """
        _require_non_empty_str("genre", genre)
        _require_non_empty_str("section_type", section_type)
        _require_non_empty_str("move", move)
        _require_non_empty_str("query_level", query_level)
        _require_non_empty_str("current_document_id", current_document_id)

        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if max_per_document is not None and (
            type(max_per_document) is not int or max_per_document < 1
        ):
            raise ValueError("max_per_document must be a positive integer or None")
        if (
            isinstance(min_similarity, bool)
            or not isinstance(min_similarity, (int, float))
            or not math.isfinite(min_similarity)
        ):
            raise ValueError("min_similarity must be a finite number")

        _, query_unit = _validate_and_normalize("query_vector", query_vector)
        if self._dimension is not None and len(query_unit) != self._dimension:
            raise ValueError(
                f"query_vector dimension mismatch: expected {self._dimension}, "
                f"got {len(query_unit)}"
            )

        bucket = self._buckets.get((genre, section_type, move))
        if not bucket:
            return ()

        scored: list[tuple[float, IndexedPassage]] = []
        for passage, unit in bucket:
            if passage.level != query_level:
                raise CrossLevelError(
                    f"Cannot compare query level {query_level!r} with passage "
                    f"{passage.id!r} level {passage.level!r}"
                )
            if passage.document_id == current_document_id or limit == 0:
                continue
            sim = math.fsum(q * p for q, p in zip(query_unit, unit))
            if sim > 1.0:
                sim = 1.0
            elif sim < -1.0:
                sim = -1.0
            if sim < min_similarity:
                continue
            scored.append((sim, passage))

        if limit == 0 or not scored:
            return ()

        scored.sort(key=lambda item: (-item[0], item[1].id))

        selected: list[RetrievedExemplar] = []
        per_document: dict[str, int] = {}
        for sim, passage in scored:
            if max_per_document is not None:
                doc_count = per_document.get(passage.document_id, 0)
                if doc_count >= max_per_document:
                    continue
                per_document[passage.document_id] = doc_count + 1
            selected.append(RetrievedExemplar(passage=passage, similarity=sim))
            if len(selected) == limit:
                break
        return tuple(selected)
