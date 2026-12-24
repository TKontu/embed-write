"""EX-01 / EX-02 same-level exemplar index and nearest-neighbour retrieval.

Unwired by design in live proposal flow until ``generation/propose.py``
retrieval wiring. Indexes corpus passages by ``(genre, section_type, move)`` and
retrieves the nearest same-level passages by exact cosine similarity, strictly
excluding ``current_document_id`` and optionally enforcing EX-03's
``max_per_document`` diversity cap.

G-03 passed (operator ruling D-193, ``experiments/results/G-03.md``, ``MV-137``):
supports optional ``128``-dim document-centered PCA projection
(``DEFAULT_PCA_DIMS = 128``, ``PcaProjection``, ``fit_pca_projection``) before
L2 normalization and cosine retrieval. ``numpy`` is imported lazily inside
``fit_pca_projection`` so importing this module remains stdlib-only.

Zero-norm passage and query vectors are rejected with ``ValueError`` (matching
``service.vectors.cosine`` and ``analysis.retrieval``). Cross-level comparisons
raise ``CrossLevelError`` (invariant I2).

Scale: bucketed lookup scans only the target ``(genre, section_type, move)``
bucket in a single pass; time O(B * d + B log B) where B is bucket size and d
is vector dimension. Untested 100k-passage memory bound is a residual.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math

from generation.exemplars import Exemplar
from service.vectors import CrossLevelError

DEFAULT_PCA_DIMS = 128

__all__ = [
    "CrossLevelError",
    "DEFAULT_PCA_DIMS",
    "ExemplarIndex",
    "IndexedPassage",
    "PcaProjection",
    "RetrievedExemplar",
    "fit_pca_projection",
]


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_finite_vector(
    name: str, vector: object, *, expected_dim: int | None = None
) -> tuple[float, ...]:
    if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a non-empty numeric sequence")
    if len(vector) == 0:
        raise ValueError(f"{name} must be non-empty")
    if expected_dim is not None and len(vector) != expected_dim:
        raise ValueError(
            f"{name} dimension mismatch: expected {expected_dim}, got {len(vector)}"
        )
    raw: list[float] = []
    for component in vector:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise ValueError(f"{name} components must be finite numbers (not bool)")
        val = float(component)
        if not math.isfinite(val):
            raise ValueError(f"{name} components must be finite")
        raw.append(val)
    return tuple(raw)


def _validate_and_normalize(
    name: str, vector: object
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    raw = _validate_finite_vector(name, vector)
    scale = 0.0
    for val in raw:
        abs_val = abs(val)
        if abs_val > scale:
            scale = abs_val
    if scale == 0.0:
        raise ValueError(f"{name} must be non-zero")
    norm = math.sqrt(math.fsum((val / scale) ** 2 for val in raw))
    unit = tuple((val / scale) / norm for val in raw)
    return raw, unit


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


@dataclass(frozen=True)
class PcaProjection:
    """Fitted same-level PCA projection for EX-01 exemplar indexing (D-193/MV-137)."""

    level: str
    input_dim: int
    output_dim: int
    mean: tuple[float, ...]
    components: tuple[tuple[float, ...], ...]
    center_by_document: bool = True

    def __post_init__(self) -> None:
        _require_non_empty_str("level", self.level)
        if type(self.input_dim) is not int or self.input_dim < 1:
            raise ValueError("input_dim must be a positive integer")
        if (
            type(self.output_dim) is not int
            or self.output_dim < 1
            or self.output_dim > self.input_dim
        ):
            raise ValueError("output_dim must be an integer in [1, input_dim]")
        if not isinstance(self.center_by_document, bool):
            raise ValueError("center_by_document must be a bool")
        mean = _validate_finite_vector("mean", self.mean, expected_dim=self.input_dim)
        if (
            not isinstance(self.components, Sequence)
            or isinstance(self.components, (str, bytes, bytearray))
            or len(self.components) != self.output_dim
        ):
            raise ValueError(
                f"components must be a sequence of length {self.output_dim}"
            )
        rows: list[tuple[float, ...]] = []
        for row in self.components:
            raw_row, _ = _validate_and_normalize("component", row)
            if len(raw_row) != self.input_dim:
                raise ValueError(
                    f"component dimension mismatch: expected {self.input_dim}, "
                    f"got {len(raw_row)}"
                )
            rows.append(raw_row)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "components", tuple(rows))

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "level": self.level,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "mean": list(self.mean),
            "components": [list(row) for row in self.components],
            "center_by_document": self.center_by_document,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PcaProjection:
        """Deserialize from a dictionary produced by ``to_dict``."""
        if not isinstance(data, Mapping):
            raise ValueError("PcaProjection data must be a mapping")
        required = ("level", "input_dim", "output_dim", "mean", "components")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"PcaProjection data missing required keys: {missing}")
        return cls(
            level=data["level"],  # type: ignore[arg-type]
            input_dim=data["input_dim"],  # type: ignore[arg-type]
            output_dim=data["output_dim"],  # type: ignore[arg-type]
            mean=data["mean"],  # type: ignore[arg-type]
            components=data["components"],  # type: ignore[arg-type]
            center_by_document=data.get("center_by_document", True),  # type: ignore[arg-type]
        )

    def project(
        self,
        vector: Sequence[float],
        *,
        level: str,
        document_mean: Sequence[float] | None = None,
    ) -> tuple[float, ...]:
        """Project a same-level vector into the PCA subspace and L2-normalize."""
        _require_non_empty_str("level", level)
        if level != self.level:
            raise CrossLevelError(
                f"Cannot project level {level!r} vector with {self.level!r} projection"
            )
        vals = _validate_finite_vector("vector", vector, expected_dim=self.input_dim)
        if document_mean is not None:
            doc_mean = _validate_finite_vector(
                "document_mean", document_mean, expected_dim=self.input_dim
            )
            centered = tuple(
                v - dm - m for v, dm, m in zip(vals, doc_mean, self.mean)
            )
        else:
            centered = tuple(v - m for v, m in zip(vals, self.mean))
        projected = tuple(
            math.fsum(c * x for c, x in zip(comp, centered))
            for comp in self.components
        )
        _, unit = _validate_and_normalize("projected vector", projected)
        return unit


def fit_pca_projection(
    passages: Iterable[IndexedPassage],
    *,
    n_components: int = DEFAULT_PCA_DIMS,
    center_by_document: bool = True,
) -> PcaProjection:
    """Fit a same-level PCA projection (default 128-dim document-centered, D-193).

    Enforces invariant I2 (all passages must share a single ``level``). Uses a
    deterministic sign convention: each principal component is oriented so the
    entry with largest absolute magnitude is positive (ties broken by first
    index). ``numpy`` is imported lazily so module import stays stdlib-only.
    """
    if type(n_components) is not int or n_components < 1:
        raise ValueError("n_components must be a positive integer")
    if not isinstance(center_by_document, bool):
        raise ValueError("center_by_document must be a bool")

    items: list[IndexedPassage] = []
    level: str | None = None
    input_dim: int | None = None
    for passage in passages:
        if not isinstance(passage, IndexedPassage):
            raise TypeError("passages must contain IndexedPassage instances")
        if level is None:
            level = passage.level
            input_dim = len(passage.vector)
        else:
            if passage.level != level:
                raise CrossLevelError(
                    f"Cannot fit PCA across mixed levels: {level!r} and {passage.level!r}"
                )
            if len(passage.vector) != input_dim:
                raise ValueError(
                    f"vector dimension mismatch: expected {input_dim}, "
                    f"got {len(passage.vector)}"
                )
        items.append(passage)

    if not items or level is None or input_dim is None:
        raise ValueError("passages must be non-empty")

    max_rank = min(len(items), input_dim)
    if n_components > max_rank:
        raise ValueError(
            f"n_components ({n_components}) exceeds min(n_passages, input_dim) ({max_rank})"
        )

    import numpy as np

    matrix = np.asarray([p.vector for p in items], dtype=np.float64)
    if not bool(np.all(np.isfinite(matrix))):
        raise ValueError("passage vectors must be finite")

    if center_by_document:
        by_doc: dict[str, list[int]] = {}
        for idx, passage in enumerate(items):
            by_doc.setdefault(passage.document_id, []).append(idx)
        for indices in by_doc.values():
            matrix[indices] -= matrix[indices].mean(axis=0)

    mean_vec = matrix.mean(axis=0)
    centered = matrix - mean_vec
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    comps = vt[:n_components].copy()
    for i in range(n_components):
        row = comps[i]
        max_idx = int(np.argmax(np.abs(row)))
        if row[max_idx] < 0.0:
            comps[i] = -row

    return PcaProjection(
        level=level,
        input_dim=input_dim,
        output_dim=n_components,
        mean=tuple(float(v) for v in mean_vec),
        components=tuple(tuple(float(v) for v in row) for row in comps),
        center_by_document=center_by_document,
    )


class ExemplarIndex:
    """Bucketed same-level exemplar index keyed by ``(genre, section_type, move)``."""

    def __init__(self, projection: PcaProjection | None = None) -> None:
        if projection is not None and not isinstance(projection, PcaProjection):
            raise TypeError("projection must be a PcaProjection or None")
        self._projection = projection
        self._buckets: dict[
            tuple[str, str, str], list[tuple[IndexedPassage, tuple[float, ...]]]
        ] = {}
        self._seen_ids: set[str] = set()
        self._dimension: int | None = (
            projection.output_dim if projection is not None else None
        )
        self._count: int = 0

    @classmethod
    def from_passages(
        cls,
        passages: Iterable[IndexedPassage],
        *,
        projection: PcaProjection | None = None,
    ) -> ExemplarIndex:
        """Stream passages into a new index, validating IDs and vector dimensions.

        When ``projection`` is set with ``center_by_document=True``, per-document
        means are computed automatically before projecting each passage.
        """
        if projection is not None and not isinstance(projection, PcaProjection):
            raise TypeError("projection must be a PcaProjection or None")
        if projection is not None and projection.center_by_document:
            items: list[IndexedPassage] = []
            by_doc: dict[str, list[tuple[float, ...]]] = {}
            for passage in passages:
                if not isinstance(passage, IndexedPassage):
                    raise TypeError("passage must be an IndexedPassage")
                if passage.level != projection.level:
                    raise CrossLevelError(
                        f"Cannot index level {passage.level!r} passage with "
                        f"{projection.level!r} projection"
                    )
                if len(passage.vector) != projection.input_dim:
                    raise ValueError(
                        f"vector dimension mismatch: expected {projection.input_dim}, "
                        f"got {len(passage.vector)}"
                    )
                items.append(passage)
                by_doc.setdefault(passage.document_id, []).append(passage.vector)
            doc_means: dict[str, tuple[float, ...]] = {}
            for doc_id, vecs in by_doc.items():
                n = len(vecs)
                doc_means[doc_id] = tuple(
                    math.fsum(v[j] for v in vecs) / n
                    for j in range(projection.input_dim)
                )
            index = cls(projection=projection)
            for passage in items:
                index.add(passage, document_mean=doc_means[passage.document_id])
            return index

        index = cls(projection=projection)
        for passage in passages:
            index.add(passage)
        return index

    @property
    def projection(self) -> PcaProjection | None:
        """Optional PCA projection applied to indexed passages and queries."""
        return self._projection

    @property
    def dimension(self) -> int | None:
        """Vector dimension of indexed passages, or ``None`` if empty."""
        return self._dimension

    def __len__(self) -> int:
        return self._count

    def add(
        self,
        passage: IndexedPassage,
        *,
        document_mean: Sequence[float] | None = None,
    ) -> None:
        """Add one ``IndexedPassage`` under ``(genre, section_type, move)``."""
        if not isinstance(passage, IndexedPassage):
            raise TypeError("passage must be an IndexedPassage")
        if passage.id in self._seen_ids:
            raise ValueError(f"duplicate passage id: {passage.id!r}")
        if self._projection is not None:
            unit = self._projection.project(
                passage.vector, level=passage.level, document_mean=document_mean
            )
            self._dimension = self._projection.output_dim
        else:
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
        query_document_mean: Sequence[float] | None = None,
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

        if self._projection is not None:
            raw_query, _ = _validate_and_normalize("query_vector", query_vector)
            query_unit = self._projection.project(
                raw_query, level=query_level, document_mean=query_document_mean
            )
        else:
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
