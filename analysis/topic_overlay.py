"""TP-01 within-level spherical k-means topic overlay and keyword labelling (G-11).

Provides a stdlib-only, deterministic within-level topic clustering and
distinctive keyword-labelling overlay mode:

- Invariant I2: clustering operates strictly within one granularity level
  (``"sentence"``, ``"block"``, or ``"section"``); mixed-level inputs raise
  ``CrossLevelError``.
- Invariant I4: emitted ``topic`` signals carry ``confidence``, ``method_ref``,
  and ``layer="provisional"`` (topic has no slow layer).
- Invariant I6: ``emit_topic_signals`` defaults to ``default_flags()`` where
  ``"topic"`` is ``enabled=False`` until gate ``G-11`` passes.
- Invariant I8: no aggregate quality or coherence score is computed or emitted.
- Invariant I9: local-only stdlib implementation with zero network calls.

Scale and memory bound:
    ``cluster_topics`` consumes ``units`` once and holds ``O(units * dim)``
    L2-normalized vectors in memory per document/level during spherical k-means
    iterations (a 100k-unit corpus bound is untested and recorded as a
    residual). ``emit_topic_signals`` streams over assignments in ``O(units)``.

Connections:
    Consumes ``Signal`` (SF-01..03), ``SignalFlag`` and ``default_flags``
    (SF-04), and ``CrossLevelError`` (invariant I2). Unwired in live
    editor/overlay UI by design until the app shell and gate ``G-11`` pass.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
import re
from typing import Any

from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from service.vectors import CrossLevelError

__all__ = [
    "CrossLevelError",
    "DEFAULT_MAX_ITER",
    "DEFAULT_TOP_K_KEYWORDS",
    "METHOD_REF",
    "TopicAssignment",
    "TopicCluster",
    "TopicOverlay",
    "TopicUnit",
    "VALID_LEVELS",
    "cluster_topics",
    "emit_topic_signals",
]

VALID_LEVELS = ("sentence", "block", "section")
METHOD_REF = "tp-01-topic-overlay"
DEFAULT_MAX_ITER = 25
DEFAULT_TOP_K_KEYWORDS = 3

_UNIT_NORM_TOL = 1e-6
_ZERO_NORM_TOL = 1e-12
_TOKEN_RE = re.compile(r"[a-z]{3,}")

_STOPWORDS = frozenset(
    {
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "and",
        "any",
        "are",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "can",
        "could",
        "did",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "into",
        "its",
        "itself",
        "just",
        "may",
        "might",
        "more",
        "most",
        "must",
        "nor",
        "not",
        "now",
        "off",
        "once",
        "only",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "too",
        "under",
        "until",
        "very",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_level(name: str, value: object) -> str:
    if not isinstance(value, str) or value not in VALID_LEVELS:
        raise ValueError(f"{name} must be one of {VALID_LEVELS}, got {value!r}")
    return value


def _require_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an int (not bool)")
    return value


def _require_positive_int(name: str, value: object) -> int:
    val = _require_int(name, value)
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {val}")
    return val


def _require_non_negative_int(name: str, value: object) -> int:
    val = _require_int(name, value)
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return val


def _require_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool)")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    return val


def _require_str_tuple(
    name: str, values: object, *, allow_empty: bool = True
) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence of non-empty strings")
    result = tuple(_require_non_empty_str(f"{name} item", item) for item in values)
    if not allow_empty and not result:
        raise ValueError(f"{name} must be non-empty")
    return result


def _validate_and_normalize(
    name: str, vector: object
) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """Validate a finite non-zero numeric sequence; return (raw, unit, norm)."""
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
    scaled_norm = math.sqrt(math.fsum((val / scale) ** 2 for val in raw))
    unit = tuple((val / scale) / scaled_norm for val in raw)
    return tuple(raw), unit, scale * scaled_norm


def _clamp_similarity(value: float) -> float:
    if value < -1.0:
        return -1.0
    if value > 1.0:
        return 1.0
    return value


def _unit_cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return _clamp_similarity(math.fsum(x * y for x, y in zip(a, b)))


def _normalize_sum(vectors: Sequence[tuple[float, ...]]) -> tuple[float, ...]:
    """Compute the L2-normalized centroid of non-empty unit vectors."""
    dim = len(vectors[0])
    summed = [math.fsum(vec[d] for vec in vectors) for d in range(dim)]
    scale = max(abs(v) for v in summed)
    if scale <= _ZERO_NORM_TOL:
        return vectors[0]
    scaled_norm = math.sqrt(math.fsum((v / scale) ** 2 for v in summed))
    if scale * scaled_norm <= _ZERO_NORM_TOL:
        return vectors[0]
    return tuple((v / scale) / scaled_norm for v in summed)


@dataclass(frozen=True)
class TopicUnit:
    """One same-level text unit with its embedding vector."""

    node_id: str
    level: str
    text: str
    vector: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str("node_id", self.node_id)
        _require_level("level", self.level)
        _require_non_empty_str("text", self.text)
        raw, _, _ = _validate_and_normalize("vector", self.vector)
        object.__setattr__(self, "vector", raw)


@dataclass(frozen=True)
class TopicCluster:
    """Frozen summary of one within-level topic cluster."""

    cluster_id: int
    level: str
    keywords: tuple[str, ...]
    label: str
    member_ids: tuple[str, ...]
    centroid: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_non_negative_int("cluster_id", self.cluster_id)
        _require_level("level", self.level)
        keywords = _require_str_tuple("keywords", self.keywords, allow_empty=True)
        object.__setattr__(self, "keywords", keywords)
        _require_non_empty_str("label", self.label)
        member_ids = _require_str_tuple("member_ids", self.member_ids, allow_empty=False)
        if len(set(member_ids)) != len(member_ids):
            raise ValueError("member_ids must be unique within a cluster")
        object.__setattr__(self, "member_ids", member_ids)

        raw_centroid, _, norm = _validate_and_normalize("centroid", self.centroid)
        if abs(norm - 1.0) > _UNIT_NORM_TOL:
            raise ValueError(
                f"centroid must be unit-normalized (L2 norm ~ 1.0), got {norm}"
            )
        object.__setattr__(self, "centroid", raw_centroid)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "level": self.level,
            "keywords": list(self.keywords),
            "label": self.label,
            "member_ids": list(self.member_ids),
            "centroid": list(self.centroid),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TopicCluster:
        if not isinstance(data, Mapping):
            raise ValueError("topic cluster data must be a mapping")
        expected_keys = {
            "cluster_id",
            "level",
            "keywords",
            "label",
            "member_ids",
            "centroid",
        }
        keys = set(data.keys())
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(keys - expected_keys)
            raise ValueError(
                f"topic cluster keys mismatch: missing={missing}, extra={extra}"
            )
        return cls(
            cluster_id=data["cluster_id"],
            level=data["level"],
            keywords=data["keywords"],
            label=data["label"],
            member_ids=data["member_ids"],
            centroid=data["centroid"],
        )


@dataclass(frozen=True)
class TopicAssignment:
    """Frozen per-unit topic cluster assignment."""

    node_id: str
    level: str
    cluster_id: int
    label: str
    keywords: tuple[str, ...]
    similarity: float
    confidence: float

    def __post_init__(self) -> None:
        _require_non_empty_str("node_id", self.node_id)
        _require_level("level", self.level)
        _require_non_negative_int("cluster_id", self.cluster_id)
        _require_non_empty_str("label", self.label)
        keywords = _require_str_tuple("keywords", self.keywords, allow_empty=True)
        object.__setattr__(self, "keywords", keywords)

        sim = _require_finite_float("similarity", self.similarity)
        if not -1.0 <= sim <= 1.0:
            raise ValueError(f"similarity must be in [-1.0, 1.0], got {sim}")
        object.__setattr__(self, "similarity", sim)

        conf = _require_finite_float("confidence", self.confidence)
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {conf}")
        object.__setattr__(self, "confidence", conf)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "level": self.level,
            "cluster_id": self.cluster_id,
            "label": self.label,
            "keywords": list(self.keywords),
            "similarity": self.similarity,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TopicAssignment:
        if not isinstance(data, Mapping):
            raise ValueError("topic assignment data must be a mapping")
        expected_keys = {
            "node_id",
            "level",
            "cluster_id",
            "label",
            "keywords",
            "similarity",
            "confidence",
        }
        keys = set(data.keys())
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(keys - expected_keys)
            raise ValueError(
                f"topic assignment keys mismatch: missing={missing}, extra={extra}"
            )
        return cls(
            node_id=data["node_id"],
            level=data["level"],
            cluster_id=data["cluster_id"],
            label=data["label"],
            keywords=data["keywords"],
            similarity=data["similarity"],
            confidence=data["confidence"],
        )


@dataclass(frozen=True)
class TopicOverlay:
    """Frozen within-level topic clustering overlay."""

    level: str
    clusters: tuple[TopicCluster, ...]
    assignments: tuple[TopicAssignment, ...]

    def __post_init__(self) -> None:
        _require_level("level", self.level)
        if not isinstance(self.clusters, Sequence) or isinstance(
            self.clusters, (str, bytes, bytearray)
        ):
            raise ValueError("clusters must be a non-empty sequence of TopicCluster")
        clusters = tuple(self.clusters)
        if not clusters:
            raise ValueError("clusters must be non-empty")

        if not isinstance(self.assignments, Sequence) or isinstance(
            self.assignments, (str, bytes, bytearray)
        ):
            raise ValueError("assignments must be a non-empty sequence of TopicAssignment")
        assignments = tuple(self.assignments)
        if not assignments:
            raise ValueError("assignments must be non-empty")

        expected_dim: int | None = None
        member_to_cluster: dict[str, TopicCluster] = {}
        for idx, cluster in enumerate(clusters):
            if not isinstance(cluster, TopicCluster):
                raise ValueError(
                    f"clusters[{idx}] must be a TopicCluster, got {type(cluster).__name__}"
                )
            if cluster.level != self.level:
                raise ValueError(
                    f"cluster {cluster.cluster_id} level {cluster.level!r} "
                    f"does not match overlay level {self.level!r}"
                )
            if cluster.cluster_id != idx:
                raise ValueError(
                    f"clusters[{idx}] must have cluster_id={idx}, got {cluster.cluster_id}"
                )
            c_dim = len(cluster.centroid)
            if expected_dim is None:
                expected_dim = c_dim
            elif c_dim != expected_dim:
                raise ValueError(
                    f"cluster {cluster.cluster_id} centroid dimension mismatch: "
                    f"expected {expected_dim}, got {c_dim}"
                )
            for mid in cluster.member_ids:
                if mid in member_to_cluster:
                    raise ValueError(f"duplicate member_id {mid!r} across clusters")
                member_to_cluster[mid] = cluster

        seen_nodes: set[str] = set()
        for idx, assignment in enumerate(assignments):
            if not isinstance(assignment, TopicAssignment):
                raise ValueError(
                    f"assignments[{idx}] must be a TopicAssignment, "
                    f"got {type(assignment).__name__}"
                )
            if assignment.level != self.level:
                raise ValueError(
                    f"assignment {assignment.node_id!r} level {assignment.level!r} "
                    f"does not match overlay level {self.level!r}"
                )
            if assignment.node_id in seen_nodes:
                raise ValueError(f"duplicate assignment node_id {assignment.node_id!r}")
            seen_nodes.add(assignment.node_id)

            owner = member_to_cluster.get(assignment.node_id)
            if owner is None:
                raise ValueError(
                    f"assignment node_id {assignment.node_id!r} not found in any cluster"
                )
            if assignment.cluster_id != owner.cluster_id:
                raise ValueError(
                    f"assignment {assignment.node_id!r} cluster_id {assignment.cluster_id} "
                    f"does not match owning cluster {owner.cluster_id}"
                )
            if assignment.label != owner.label or assignment.keywords != owner.keywords:
                raise ValueError(
                    f"assignment {assignment.node_id!r} label/keywords do not match "
                    f"cluster {owner.cluster_id}"
                )

        if seen_nodes != set(member_to_cluster.keys()):
            raise ValueError("assignments and cluster member_ids must cover the same nodes")

        object.__setattr__(self, "clusters", clusters)
        object.__setattr__(self, "assignments", assignments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "clusters": [c.to_dict() for c in self.clusters],
            "assignments": [a.to_dict() for a in self.assignments],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TopicOverlay:
        if not isinstance(data, Mapping):
            raise ValueError("topic overlay data must be a mapping")
        expected_keys = {"level", "clusters", "assignments"}
        keys = set(data.keys())
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(keys - expected_keys)
            raise ValueError(
                f"topic overlay keys mismatch: missing={missing}, extra={extra}"
            )
        raw_clusters = data["clusters"]
        if not isinstance(raw_clusters, Sequence) or isinstance(
            raw_clusters, (str, bytes, bytearray)
        ):
            raise ValueError("clusters must be a sequence")
        raw_assignments = data["assignments"]
        if not isinstance(raw_assignments, Sequence) or isinstance(
            raw_assignments, (str, bytes, bytearray)
        ):
            raise ValueError("assignments must be a sequence")

        clusters = tuple(TopicCluster.from_dict(item) for item in raw_clusters)
        assignments = tuple(TopicAssignment.from_dict(item) for item in raw_assignments)
        return cls(
            level=data["level"],
            clusters=clusters,
            assignments=assignments,
        )


def _init_centroids(
    unit_vectors: Sequence[tuple[float, ...]],
    n_clusters: int,
    seed: int,
) -> list[tuple[float, ...]]:
    """Deterministic seeded k-means++ initialization over unit vectors."""
    rng = random.Random(seed)
    n_units = len(unit_vectors)
    first_idx = rng.randrange(n_units)
    chosen = [first_idx]
    chosen_set = {first_idx}
    centroids = [unit_vectors[first_idx]]

    # Track minimum cosine distance to any chosen centroid for each unit.
    min_dist = [
        max(0.0, 1.0 - _unit_cosine(vec, centroids[0])) for vec in unit_vectors
    ]

    for _ in range(1, n_clusters):
        weights = [
            0.0 if i in chosen_set else min_dist[i] * min_dist[i]
            for i in range(n_units)
        ]
        total_weight = math.fsum(weights)
        if total_weight > 0.0:
            threshold = rng.random() * total_weight
            cumulative = 0.0
            next_idx = -1
            for i, w in enumerate(weights):
                if w <= 0.0:
                    continue
                cumulative += w
                if cumulative >= threshold:
                    next_idx = i
                    break
            if next_idx < 0:
                next_idx = next(i for i in range(n_units) if i not in chosen_set)
        else:
            next_idx = next(i for i in range(n_units) if i not in chosen_set)

        chosen.append(next_idx)
        chosen_set.add(next_idx)
        new_centroid = unit_vectors[next_idx]
        centroids.append(new_centroid)
        for i, vec in enumerate(unit_vectors):
            dist = max(0.0, 1.0 - _unit_cosine(vec, new_centroid))
            if dist < min_dist[i]:
                min_dist[i] = dist

    return centroids


def _extract_keywords(
    cluster_texts: Sequence[Sequence[str]],
    top_k_keywords: int,
) -> list[tuple[str, ...]]:
    """Extract distinctive keywords per cluster using cluster-level TF-IDF."""
    n_clusters = len(cluster_texts)
    cluster_tfs: list[Counter[str]] = []
    cluster_df: Counter[str] = Counter()

    for texts in cluster_texts:
        tf: Counter[str] = Counter()
        for text in texts:
            for token in _TOKEN_RE.findall(text.lower()):
                if token not in _STOPWORDS:
                    tf[token] += 1
        cluster_tfs.append(tf)
        for term in tf:
            cluster_df[term] += 1

    keywords_per_cluster: list[tuple[str, ...]] = []
    for tf in cluster_tfs:
        if not tf:
            keywords_per_cluster.append(())
            continue
        ranked = sorted(
            tf.items(),
            key=lambda item: (
                -(item[1] * math.log((1 + n_clusters) / (1 + cluster_df[item[0]]))),
                item[0],
            ),
        )
        keywords_per_cluster.append(tuple(term for term, _ in ranked[:top_k_keywords]))
    return keywords_per_cluster


def _try_import_numpy(force_numpy: bool | None) -> Any:
    """Lazy-import numpy while preserving zero top-level ML imports (I9)."""
    if force_numpy is False:
        return None
    if force_numpy is True:
        import numpy as np

        return np
    try:
        import numpy as np

        return np
    except ImportError:
        return None


def _init_centroids_numpy(
    unit_mat: Any,
    n_clusters: int,
    seed: int,
    np: Any,
) -> Any:
    """Deterministic seeded k-means++ initialization over unit vectors (NumPy)."""
    rng = random.Random(seed)
    n_units = int(unit_mat.shape[0])
    first_idx = rng.randrange(n_units)
    chosen = [first_idx]
    chosen_set = {first_idx}

    sims = np.clip(unit_mat @ unit_mat[first_idx], -1.0, 1.0)
    min_dist = np.maximum(0.0, 1.0 - sims)

    for _ in range(1, n_clusters):
        weights = min_dist * min_dist
        weights[chosen] = 0.0
        weights_list = weights.tolist()
        total_weight = math.fsum(weights_list)
        if total_weight > 0.0:
            threshold = rng.random() * total_weight
            cumulative = 0.0
            next_idx = -1
            for i, w in enumerate(weights_list):
                if w <= 0.0:
                    continue
                cumulative += w
                if cumulative >= threshold:
                    next_idx = i
                    break
            if next_idx < 0:
                next_idx = next(i for i in range(n_units) if i not in chosen_set)
        else:
            next_idx = next(i for i in range(n_units) if i not in chosen_set)

        chosen.append(next_idx)
        chosen_set.add(next_idx)
        new_sims = np.clip(unit_mat @ unit_mat[next_idx], -1.0, 1.0)
        new_dist = np.maximum(0.0, 1.0 - new_sims)
        np.minimum(min_dist, new_dist, out=min_dist)

    return unit_mat[chosen].copy()


def _cluster_spherical_kmeans_numpy(
    consumed: Sequence[TopicUnit],
    *,
    n_clusters: int,
    max_iter: int,
    seed: int,
    np: Any,
) -> tuple[list[int], Any, Any]:
    """Vectorized float64 spherical k-means with exact stdlib parity."""
    n_units = len(consumed)
    raw_mat = np.asarray([u.vector for u in consumed], dtype=np.float64)
    if not np.all(np.isfinite(raw_mat)):
        raise ValueError("unit.vector components must be finite")
    scales = np.max(np.abs(raw_mat), axis=1, keepdims=True)
    if np.any(scales == 0.0):
        raise ValueError("unit.vector must be non-zero")
    scaled = raw_mat / scales
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    unit_mat = scaled / norms

    centroids = _init_centroids_numpy(unit_mat, n_clusters, seed, np)
    assignments: Any = None
    row_idx = np.arange(n_units)

    for _ in range(max_iter):
        sims_mat = np.clip(unit_mat @ centroids.T, -1.0, 1.0)
        new_assignments = np.argmax(sims_mat, axis=1)
        counts = np.bincount(new_assignments, minlength=n_clusters)

        if np.any(counts == 0):
            new_sims = sims_mat[row_idx, new_assignments].tolist()
            new_assign_list = new_assignments.tolist()
            counts_list = counts.tolist()
            for empty_c in range(n_clusters):
                if counts_list[empty_c] > 0:
                    continue
                donor_idx = min(
                    (
                        idx
                        for idx in range(n_units)
                        if counts_list[new_assign_list[idx]] > 1
                    ),
                    key=lambda idx: (new_sims[idx], consumed[idx].node_id),
                )
                old_c = new_assign_list[donor_idx]
                counts_list[old_c] -= 1
                counts_list[empty_c] += 1
                new_assign_list[donor_idx] = empty_c
                new_sims[donor_idx] = 1.0
            new_assignments = np.asarray(new_assign_list, dtype=np.intp)

        new_centroids = np.empty_like(centroids)
        for c in range(n_clusters):
            mask = new_assignments == c
            summed = unit_mat[mask].sum(axis=0)
            scale = float(np.max(np.abs(summed)))
            if scale <= _ZERO_NORM_TOL:
                new_centroids[c] = unit_mat[int(np.flatnonzero(mask)[0])]
            else:
                scaled_c = summed / scale
                scaled_norm = float(np.linalg.norm(scaled_c))
                if scale * scaled_norm <= _ZERO_NORM_TOL:
                    new_centroids[c] = unit_mat[int(np.flatnonzero(mask)[0])]
                else:
                    new_centroids[c] = scaled_c / scaled_norm
        centroids = new_centroids

        if assignments is not None and np.array_equal(new_assignments, assignments):
            break
        assignments = new_assignments

    assert assignments is not None
    return assignments.tolist(), centroids, unit_mat


def cluster_topics(
    units: Iterable[TopicUnit],
    *,
    n_clusters: int,
    max_iter: int = DEFAULT_MAX_ITER,
    top_k_keywords: int = DEFAULT_TOP_K_KEYWORDS,
    seed: int = 0,
    _use_numpy: bool | None = None,
) -> TopicOverlay:
    """Cluster same-level units via deterministic spherical k-means and label them.

    Uses a lazy-imported NumPy float64 vectorized fast path when available (or
    controlled explicitly via ``_use_numpy``), with exact pure-stdlib fallback
    and zero top-level NumPy import (invariant I9).

    Raises ``CrossLevelError`` if units span multiple granularity levels
    (invariant I2), ``TypeError`` if any item is not a ``TopicUnit``, and
    ``ValueError`` on empty input, duplicate ``node_id``s, vector dimension
    mismatch, or invalid hyperparameters.
    """
    _require_positive_int("n_clusters", n_clusters)
    _require_positive_int("max_iter", max_iter)
    _require_positive_int("top_k_keywords", top_k_keywords)
    _require_int("seed", seed)
    if _use_numpy is not None and type(_use_numpy) is not bool:
        raise ValueError("_use_numpy must be a bool or None")

    np_mod = _try_import_numpy(_use_numpy)

    consumed: list[TopicUnit] = []
    unit_vectors: list[tuple[float, ...]] = []
    seen_ids: set[str] = set()
    level: str | None = None
    dimension: int | None = None

    for item in units:
        if not isinstance(item, TopicUnit):
            raise TypeError(
                f"units elements must be TopicUnit, got {type(item).__name__}"
            )
        if item.node_id in seen_ids:
            raise ValueError(f"duplicate node_id {item.node_id!r}")
        seen_ids.add(item.node_id)

        if level is None:
            level = item.level
        elif item.level != level:
            raise CrossLevelError(
                f"Cannot mix unit level {item.level!r} with level {level!r}"
            )

        if np_mod is None:
            _, norm_vec, _ = _validate_and_normalize("unit.vector", item.vector)
            vec_dim = len(norm_vec)
            if dimension is None:
                dimension = vec_dim
            elif vec_dim != dimension:
                raise ValueError(
                    f"vector dimension mismatch: expected {dimension}, got {vec_dim}"
                )
            unit_vectors.append(norm_vec)
        else:
            vec_dim = len(item.vector)
            if vec_dim == 0:
                raise ValueError("unit.vector must be non-empty")
            if dimension is None:
                dimension = vec_dim
            elif vec_dim != dimension:
                raise ValueError(
                    f"vector dimension mismatch: expected {dimension}, got {vec_dim}"
                )

        consumed.append(item)

    if not consumed or level is None:
        raise ValueError("units must not be empty")
    if n_clusters > len(consumed):
        raise ValueError(
            f"n_clusters ({n_clusters}) cannot exceed number of units ({len(consumed)})"
        )

    n_units = len(consumed)
    centroids_mat: Any = None
    unit_mat: Any = None
    centroids: list[tuple[float, ...]] = []

    if np_mod is not None:
        assignments, centroids_mat, unit_mat = _cluster_spherical_kmeans_numpy(
            consumed,
            n_clusters=n_clusters,
            max_iter=max_iter,
            seed=seed,
            np=np_mod,
        )
    else:
        centroids = _init_centroids(unit_vectors, n_clusters, seed)
        assignments = [-1] * n_units

        for _ in range(max_iter):
            new_assignments = [0] * n_units
            new_sims = [0.0] * n_units
            members_by_cluster: list[list[int]] = [[] for _ in range(n_clusters)]

            for i, vec in enumerate(unit_vectors):
                best_c = 0
                best_sim = _unit_cosine(vec, centroids[0])
                for c in range(1, n_clusters):
                    sim = _unit_cosine(vec, centroids[c])
                    if sim > best_sim:
                        best_sim = sim
                        best_c = c
                new_assignments[i] = best_c
                new_sims[i] = best_sim
                members_by_cluster[best_c].append(i)

            # Deterministic empty-cluster recovery: move the unit with lowest
            # similarity to its current centroid (tie-broken by node_id) from a
            # cluster with more than one member.
            for empty_c in range(n_clusters):
                if members_by_cluster[empty_c]:
                    continue
                donor_idx = min(
                    (
                        idx
                        for c in range(n_clusters)
                        if len(members_by_cluster[c]) > 1
                        for idx in members_by_cluster[c]
                    ),
                    key=lambda idx: (new_sims[idx], consumed[idx].node_id),
                )
                old_c = new_assignments[donor_idx]
                members_by_cluster[old_c].remove(donor_idx)
                members_by_cluster[empty_c].append(donor_idx)
                new_assignments[donor_idx] = empty_c
                new_sims[donor_idx] = 1.0

            centroids = [
                _normalize_sum([unit_vectors[idx] for idx in members_by_cluster[c]])
                for c in range(n_clusters)
            ]

            if new_assignments == assignments:
                break
            assignments = new_assignments

    # Group final members per raw cluster and sort canonically by
    # (-len(member_ids), member_ids[0]).
    raw_members: list[list[int]] = [[] for _ in range(n_clusters)]
    for i, c in enumerate(assignments):
        raw_members[c].append(i)

    raw_order = sorted(
        range(n_clusters),
        key=lambda c: (
            -len(raw_members[c]),
            min(consumed[idx].node_id for idx in raw_members[c]),
        ),
    )

    ordered_member_indices = [raw_members[old_c] for old_c in raw_order]
    if np_mod is not None:
        ordered_centroids_mat = centroids_mat[raw_order]
        ordered_centroids = [tuple(row) for row in ordered_centroids_mat.tolist()]
    else:
        ordered_centroids_mat = None
        ordered_centroids = [centroids[old_c] for old_c in raw_order]
    old_to_new = {old_c: new_c for new_c, old_c in enumerate(raw_order)}

    cluster_texts = [
        [consumed[idx].text for idx in member_idxs]
        for member_idxs in ordered_member_indices
    ]
    keywords_per_cluster = _extract_keywords(cluster_texts, top_k_keywords)

    topic_clusters: list[TopicCluster] = []
    for new_c, member_idxs in enumerate(ordered_member_indices):
        member_ids = tuple(sorted(consumed[idx].node_id for idx in member_idxs))
        keywords = keywords_per_cluster[new_c]
        label = ", ".join(keywords) if keywords else f"topic-{new_c}"
        topic_clusters.append(
            TopicCluster(
                cluster_id=new_c,
                level=level,
                keywords=keywords,
                label=label,
                member_ids=member_ids,
                centroid=ordered_centroids[new_c],
            )
        )

    topic_assignments: list[TopicAssignment] = []
    if np_mod is not None:
        new_c_list = [old_to_new[c] for c in assignments]
        final_sims = np_mod.clip(
            np_mod.einsum("ij,ij->i", unit_mat, ordered_centroids_mat[new_c_list]),
            -1.0,
            1.0,
        ).tolist()
        for i, unit in enumerate(consumed):
            new_c = new_c_list[i]
            cluster = topic_clusters[new_c]
            similarity = float(final_sims[i])
            confidence = max(0.0, min(1.0, similarity))
            topic_assignments.append(
                TopicAssignment(
                    node_id=unit.node_id,
                    level=level,
                    cluster_id=new_c,
                    label=cluster.label,
                    keywords=cluster.keywords,
                    similarity=similarity,
                    confidence=confidence,
                )
            )
    else:
        for i, unit in enumerate(consumed):
            new_c = old_to_new[assignments[i]]
            cluster = topic_clusters[new_c]
            similarity = _unit_cosine(unit_vectors[i], cluster.centroid)
            confidence = max(0.0, min(1.0, similarity))
            topic_assignments.append(
                TopicAssignment(
                    node_id=unit.node_id,
                    level=level,
                    cluster_id=new_c,
                    label=cluster.label,
                    keywords=cluster.keywords,
                    similarity=similarity,
                    confidence=confidence,
                )
            )

    return TopicOverlay(
        level=level,
        clusters=tuple(topic_clusters),
        assignments=tuple(topic_assignments),
    )


def emit_topic_signals(
    overlay: TopicOverlay,
    *,
    computed_at: str,
    flags: Mapping[str, SignalFlag] | None = None,
    method_ref: str = METHOD_REF,
) -> list[Signal]:
    """Emit G-11-gated ``provisional`` ``topic`` ``Signal``s for an overlay.

    Defaults ``flags`` to ``default_flags()`` (where ``"topic"`` is
    ``enabled=False`` until gate ``G-11`` passes, invariant I6). Returns ``[]``
    if ``"topic"`` is missing or disabled.
    """
    if not isinstance(overlay, TopicOverlay):
        raise TypeError(
            f"overlay must be a TopicOverlay, got {type(overlay).__name__}"
        )
    _require_non_empty_str("computed_at", computed_at)
    _require_non_empty_str("method_ref", method_ref)

    if flags is not None and not isinstance(flags, Mapping):
        raise TypeError(f"flags must be a mapping or None, got {type(flags).__name__}")

    active_flags = default_flags() if flags is None else flags
    flag = active_flags.get("topic")
    if flag is None or not flag.enabled:
        return []

    return [
        Signal(
            node_id=assignment.node_id,
            level=assignment.level,
            kind="topic",
            value={
                "cluster_id": assignment.cluster_id,
                "label": assignment.label,
                "keywords": list(assignment.keywords),
                "similarity": assignment.similarity,
            },
            confidence=assignment.confidence,
            method_ref=method_ref,
            layer="provisional",
            computed_at=computed_at,
        )
        for assignment in overlay.assignments
    ]
