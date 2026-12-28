"""RG-01 / RG-05 genre register profile and register-fit signal (G-06).

Builds a deterministic per-``(genre, move)`` style profile from same-level style
embeddings in a single streaming pass (RG-01), assesses per-unit cosine style
distance with support-scaled confidence (RG-05), and emits a G-06-gated
``register_fit`` ``Signal`` (default off per invariant I6; never combined into
an aggregate quality score per invariant I8).

Scale and memory bound:
    ``build_genre_profile`` consumes any ``Iterable[StyleSample]`` in one pass
    without retaining raw corpus vectors. Memory is bounded by
    ``O(moves * dim + moves * distinct_docs)``: one running vector sum of length
    ``dim``, a set of distinct document IDs, and scalar Welford accumulators per
    move. ``mean_distance`` is mathematically exact (``1 - ||sum_u|| / n``);
    ``std_distance`` uses streaming online Welford variance of cosine distance
    against the running unit centroid (exact ``0.0`` for ``n == 1`` or identical
    vectors, deterministic for a given stream order). Verified at ``100,000``-
    sample single-pass streaming scale (``500`` documents × ``5`` moves × ``40``
    sentences) in ``tests/test_register_profile.py``.

Connections:
    Consumes ``Signal``, ``LAYERS`` (SF-01..03), ``SignalFlag``,
    ``default_flags`` (SF-04), and ``CrossLevelError`` / ``LevelVector``
    (invariant I2). Production caller: ``analysis/live_register_pilot.py``.
    G-06-gated ``register_fit`` signal remains default off until gate G-06
    passes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import LAYERS, Signal
from service.vectors import CrossLevelError, LevelVector

__all__ = [
    "CrossLevelError",
    "DEFAULT_MIN_SUPPORT",
    "GenreRegisterProfile",
    "LEVELS",
    "METHOD_REF",
    "MoveStyleProfile",
    "RegisterFitAssessment",
    "StyleSample",
    "assess_register_fit",
    "build_genre_profile",
    "emit_register_signal",
]

LEVELS = frozenset({"sentence", "block", "section"})
METHOD_REF = "rg-01-rg-05-genre-register-profile"
DEFAULT_MIN_SUPPORT = 5

_UNIT_NORM_TOL = 1e-6
_ZERO_NORM_TOL = 1e-12
_STD_EPS = 1e-12


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_level(name: str, value: object) -> str:
    if not isinstance(value, str) or value not in LEVELS:
        raise ValueError(f"{name} must be one of {sorted(LEVELS)}, got {value!r}")
    return value


def _require_positive_int(name: str, value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer (not bool)")
    return value


def _require_non_negative_int(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (not bool)")
    return value


def _require_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool)")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    return val


def _unwrap_level_vector(
    name: str, vector: object, *, expected_level: str
) -> object:
    """Enforce I2 level match for ``LevelVector`` and unwrap its numeric tuple."""
    if isinstance(vector, LevelVector):
        if vector.level.value != expected_level:
            raise CrossLevelError(
                f"Cannot use {vector.level.value!r} LevelVector for {name} "
                f"at level {expected_level!r}"
            )
        return vector.values
    return vector


def _validate_vector(name: str, vector: object) -> tuple[float, ...]:
    """Validate a finite non-zero numeric sequence and return a float tuple."""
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
    return tuple(raw)


def _normalize_float_tuple(
    name: str, values: Sequence[float]
) -> tuple[tuple[float, ...], float]:
    """Normalize a validated non-zero float sequence; return (unit, norm)."""
    scale = 0.0
    for val in values:
        abs_val = abs(val)
        if abs_val > scale:
            scale = abs_val
    if scale == 0.0:
        raise ValueError(f"{name} must be non-zero")
    inv_scale = 1.0 / scale
    scaled_norm = math.sqrt(math.fsum((val * inv_scale) ** 2 for val in values))
    inv_norm = inv_scale / scaled_norm
    unit = tuple(val * inv_norm for val in values)
    return unit, scale * scaled_norm


def _validate_and_normalize(
    name: str, vector: object
) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """Validate a finite non-zero numeric sequence; return (raw, unit, norm)."""
    raw = _validate_vector(name, vector)
    unit, norm = _normalize_float_tuple(name, raw)
    return raw, unit, norm


def _vector_norm(values: Sequence[float]) -> float:
    scale = 0.0
    for val in values:
        abs_val = abs(val)
        if abs_val > scale:
            scale = abs_val
    if scale == 0.0:
        return 0.0
    return scale * math.sqrt(math.fsum((val / scale) ** 2 for val in values))


def _clamp_distance(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 2.0:
        return 2.0
    return value


@dataclass(frozen=True)
class StyleSample:
    """One same-level style embedding sample from a corpus document."""

    document_id: str
    genre: str
    move: str
    level: str
    vector: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str("document_id", self.document_id)
        _require_non_empty_str("genre", self.genre)
        _require_non_empty_str("move", self.move)
        _require_level("level", self.level)
        unwrapped = _unwrap_level_vector("vector", self.vector, expected_level=self.level)
        raw = _validate_vector("vector", unwrapped)
        object.__setattr__(self, "vector", raw)


@dataclass(frozen=True)
class MoveStyleProfile:
    """Frozen style centroid and distance dispersion for one ``(genre, move)``."""

    genre: str
    move: str
    level: str
    dimension: int
    sample_count: int
    document_support: int
    centroid: tuple[float, ...]
    mean_distance: float
    std_distance: float

    def __post_init__(self) -> None:
        _require_non_empty_str("genre", self.genre)
        _require_non_empty_str("move", self.move)
        _require_level("level", self.level)
        _require_positive_int("dimension", self.dimension)
        _require_positive_int("sample_count", self.sample_count)
        _require_positive_int("document_support", self.document_support)
        if self.document_support > self.sample_count:
            raise ValueError("document_support cannot exceed sample_count")

        raw_centroid, _, norm = _validate_and_normalize("centroid", self.centroid)
        if len(raw_centroid) != self.dimension:
            raise ValueError(
                f"centroid dimension mismatch: expected {self.dimension}, "
                f"got {len(raw_centroid)}"
            )
        if abs(norm - 1.0) > _UNIT_NORM_TOL:
            raise ValueError(
                f"centroid must be unit-normalized (L2 norm ~ 1.0), got {norm}"
            )
        object.__setattr__(self, "centroid", raw_centroid)

        mean_d = _require_finite_float("mean_distance", self.mean_distance)
        if not 0.0 <= mean_d <= 2.0:
            raise ValueError(f"mean_distance must be in [0.0, 2.0], got {mean_d}")
        object.__setattr__(self, "mean_distance", mean_d)

        std_d = _require_finite_float("std_distance", self.std_distance)
        if std_d < 0.0:
            raise ValueError(f"std_distance must be >= 0.0, got {std_d}")
        object.__setattr__(self, "std_distance", std_d)

    def to_dict(self) -> dict[str, Any]:
        return {
            "genre": self.genre,
            "move": self.move,
            "level": self.level,
            "dimension": self.dimension,
            "sample_count": self.sample_count,
            "document_support": self.document_support,
            "centroid": list(self.centroid),
            "mean_distance": self.mean_distance,
            "std_distance": self.std_distance,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MoveStyleProfile:
        if not isinstance(data, Mapping):
            raise ValueError("move profile data must be a mapping")
        expected_keys = {
            "genre",
            "move",
            "level",
            "dimension",
            "sample_count",
            "document_support",
            "centroid",
            "mean_distance",
            "std_distance",
        }
        keys = set(data.keys())
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(keys - expected_keys)
            raise ValueError(
                f"move profile keys mismatch: missing={missing}, extra={extra}"
            )
        return cls(
            genre=data["genre"],
            move=data["move"],
            level=data["level"],
            dimension=data["dimension"],
            sample_count=data["sample_count"],
            document_support=data["document_support"],
            centroid=data["centroid"],
            mean_distance=data["mean_distance"],
            std_distance=data["std_distance"],
        )


@dataclass(frozen=True)
class GenreRegisterProfile:
    """Frozen genre style profile keyed deterministically by move."""

    genre: str
    level: str
    dimension: int
    min_support: int
    profiles: Mapping[str, MoveStyleProfile]

    def __post_init__(self) -> None:
        _require_non_empty_str("genre", self.genre)
        _require_level("level", self.level)
        _require_positive_int("dimension", self.dimension)
        _require_positive_int("min_support", self.min_support)
        if not isinstance(self.profiles, Mapping) or len(self.profiles) == 0:
            raise ValueError("profiles must be a non-empty mapping of move to MoveStyleProfile")

        ordered: dict[str, MoveStyleProfile] = {}
        for move_key in sorted(self.profiles.keys(), key=lambda k: str(k)):
            _require_non_empty_str("move key", move_key)
            mp = self.profiles[move_key]
            if not isinstance(mp, MoveStyleProfile):
                raise ValueError(
                    f"profile for move {move_key!r} must be a MoveStyleProfile"
                )
            if mp.move != move_key:
                raise ValueError(
                    f"profile key {move_key!r} does not match move {mp.move!r}"
                )
            if mp.genre != self.genre:
                raise ValueError(
                    f"profile for move {move_key!r} has genre {mp.genre!r}, "
                    f"expected {self.genre!r}"
                )
            if mp.level != self.level:
                raise ValueError(
                    f"profile for move {move_key!r} has level {mp.level!r}, "
                    f"expected {self.level!r}"
                )
            if mp.dimension != self.dimension:
                raise ValueError(
                    f"profile for move {move_key!r} has dimension {mp.dimension}, "
                    f"expected {self.dimension}"
                )
            ordered[move_key] = mp
        object.__setattr__(self, "profiles", MappingProxyType(ordered))

    def profile_for(self, move: str) -> MoveStyleProfile | None:
        """Return the ``MoveStyleProfile`` for ``move``, or ``None`` if absent."""
        if not isinstance(move, str):
            return None
        return self.profiles.get(move)

    def moves(self) -> tuple[str, ...]:
        """Return deterministically sorted move names present in this profile."""
        return tuple(self.profiles.keys())

    def to_dict(self) -> dict[str, Any]:
        return {
            "genre": self.genre,
            "level": self.level,
            "dimension": self.dimension,
            "min_support": self.min_support,
            "profiles": {move: mp.to_dict() for move, mp in self.profiles.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GenreRegisterProfile:
        if not isinstance(data, Mapping):
            raise ValueError("genre register profile data must be a mapping")
        expected_keys = {"genre", "level", "dimension", "min_support", "profiles"}
        keys = set(data.keys())
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(keys - expected_keys)
            raise ValueError(
                f"genre register profile keys mismatch: missing={missing}, extra={extra}"
            )
        raw_profiles = data["profiles"]
        if not isinstance(raw_profiles, Mapping) or len(raw_profiles) == 0:
            raise ValueError("profiles must be a non-empty mapping")
        parsed_profiles: dict[str, MoveStyleProfile] = {}
        for move_key, mp_data in raw_profiles.items():
            _require_non_empty_str("move key", move_key)
            parsed_profiles[move_key] = MoveStyleProfile.from_dict(mp_data)
        return cls(
            genre=data["genre"],
            level=data["level"],
            dimension=data["dimension"],
            min_support=data["min_support"],
            profiles=parsed_profiles,
        )


@dataclass(frozen=True)
class RegisterFitAssessment:
    """Frozen per-unit register-fit distance and support-scaled confidence."""

    node_id: str
    genre: str
    move: str
    level: str
    distance: float
    z_distance: float | None
    confidence: float
    document_support: int
    sufficient_support: bool

    def __post_init__(self) -> None:
        _require_non_empty_str("node_id", self.node_id)
        _require_non_empty_str("genre", self.genre)
        _require_non_empty_str("move", self.move)
        _require_level("level", self.level)

        dist = _require_finite_float("distance", self.distance)
        if not 0.0 <= dist <= 2.0:
            raise ValueError(f"distance must be in [0.0, 2.0], got {dist}")
        object.__setattr__(self, "distance", dist)

        if self.z_distance is not None:
            z_val = _require_finite_float("z_distance", self.z_distance)
            object.__setattr__(self, "z_distance", z_val)

        conf = _require_finite_float("confidence", self.confidence)
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {conf}")
        object.__setattr__(self, "confidence", conf)

        _require_non_negative_int("document_support", self.document_support)
        if not isinstance(self.sufficient_support, bool):
            raise ValueError("sufficient_support must be a bool")


class _MoveAccumulator:
    """Streaming O(d + distinct_docs) accumulator for one move bucket."""

    __slots__ = ("sum_u", "count", "docs", "w_mean", "w_m2")

    def __init__(self, dimension: int) -> None:
        self.sum_u: list[float] = [0.0] * dimension
        self.count: int = 0
        self.docs: set[str] = set()
        self.w_mean: float = 0.0
        self.w_m2: float = 0.0

    def update(self, document_id: str, unit_vec: tuple[float, ...]) -> None:
        self.count += 1
        self.docs.add(document_id)
        sum_u = self.sum_u
        scale = 0.0
        for idx, val in enumerate(unit_vec):
            s = sum_u[idx] + val
            sum_u[idx] = s
            abs_s = abs(s)
            if abs_s > scale:
                scale = abs_s
        if scale > 0.0:
            inv_scale = 1.0 / scale
            norm = scale * math.sqrt(math.fsum((s * inv_scale) ** 2 for s in sum_u))
        else:
            norm = 0.0
        if norm > _ZERO_NORM_TOL:
            inv_norm = 1.0 / norm
            cos_running = math.fsum(u * s for u, s in zip(unit_vec, sum_u)) * inv_norm
            dist = _clamp_distance(1.0 - cos_running)
        else:
            dist = 1.0
        delta = dist - self.w_mean
        self.w_mean += delta / self.count
        delta2 = dist - self.w_mean
        self.w_m2 += delta * delta2


def build_genre_profile(
    samples: Iterable[StyleSample],
    *,
    genre: str,
    level: str = "sentence",
    min_support: int = DEFAULT_MIN_SUPPORT,
) -> GenreRegisterProfile:
    """Build a ``GenreRegisterProfile`` in a single streaming pass.

    Raises ``CrossLevelError`` if any sample's level differs from ``level``
    (invariant I2), and ``ValueError`` on empty input, genre or dimension
    mismatch, invalid arguments, or a degenerate zero-norm move centroid.
    """
    _require_non_empty_str("genre", genre)
    _require_level("level", level)
    _require_positive_int("min_support", min_support)
    if isinstance(samples, (str, bytes, bytearray)):
        raise TypeError(
            f"samples must be an iterable of StyleSample, not {type(samples).__name__}"
        )

    dimension: int | None = None
    accumulators: dict[str, _MoveAccumulator] = {}

    for sample in samples:
        if not isinstance(sample, StyleSample):
            raise TypeError(f"sample must be a StyleSample, got {type(sample).__name__}")
        if sample.level != level:
            raise CrossLevelError(
                f"Cannot mix sample level {sample.level!r} into profile level {level!r}"
            )
        if sample.genre != genre:
            raise ValueError(
                f"sample genre {sample.genre!r} does not match expected genre {genre!r}"
            )
        sample_dim = len(sample.vector)
        if dimension is None:
            dimension = sample_dim
        elif sample_dim != dimension:
            raise ValueError(
                f"vector dimension mismatch: expected {dimension}, got {sample_dim}"
            )

        unit_vec, _ = _normalize_float_tuple("sample.vector", sample.vector)
        acc = accumulators.get(sample.move)
        if acc is None:
            acc = _MoveAccumulator(dimension)
            accumulators[sample.move] = acc
        acc.update(sample.document_id, unit_vec)

    if dimension is None or not accumulators:
        raise ValueError("samples must not be empty")

    profiles: dict[str, MoveStyleProfile] = {}
    for move in sorted(accumulators.keys()):
        acc = accumulators[move]
        norm_sum = _vector_norm(acc.sum_u)
        if norm_sum <= _ZERO_NORM_TOL:
            raise ValueError(
                f"degenerate zero-norm centroid for move {move!r} in genre {genre!r}"
            )
        centroid = tuple(val / norm_sum for val in acc.sum_u)
        mean_distance = _clamp_distance(1.0 - (norm_sum / acc.count))
        std_distance = (
            0.0 if acc.count == 1 else math.sqrt(max(0.0, acc.w_m2 / acc.count))
        )
        profiles[move] = MoveStyleProfile(
            genre=genre,
            move=move,
            level=level,
            dimension=dimension,
            sample_count=acc.count,
            document_support=len(acc.docs),
            centroid=centroid,
            mean_distance=mean_distance,
            std_distance=std_distance,
        )

    return GenreRegisterProfile(
        genre=genre,
        level=level,
        dimension=dimension,
        min_support=min_support,
        profiles=profiles,
    )


def assess_register_fit(
    profile: GenreRegisterProfile,
    *,
    node_id: str,
    level: str,
    move: str,
    vector: Sequence[float] | LevelVector,
) -> RegisterFitAssessment | None:
    """Assess one unit's cosine style distance to its ``(genre, move)`` profile.

    Enforces invariant I2 by raising ``CrossLevelError`` when ``level`` differs
    from ``profile.level`` or when a ``LevelVector`` carries a mismatched level.
    Returns ``None`` if ``move`` is absent from ``profile`` (unknown moves are
    never guessed).
    """
    if not isinstance(profile, GenreRegisterProfile):
        raise TypeError(
            f"profile must be a GenreRegisterProfile, got {type(profile).__name__}"
        )
    _require_non_empty_str("node_id", node_id)
    _require_level("level", level)
    _require_non_empty_str("move", move)
    unwrapped = _unwrap_level_vector("vector", vector, expected_level=level)
    _, unit_vec, _ = _validate_and_normalize("vector", unwrapped)

    if level != profile.level:
        raise CrossLevelError(
            f"Cannot compare query level {level!r} with profile level {profile.level!r}"
        )
    if len(unit_vec) != profile.dimension:
        raise ValueError(
            f"vector dimension mismatch: expected {profile.dimension}, "
            f"got {len(unit_vec)}"
        )

    move_profile = profile.profile_for(move)
    if move_profile is None:
        return None

    cos_sim = math.fsum(u * c for u, c in zip(unit_vec, move_profile.centroid))
    distance = _clamp_distance(1.0 - cos_sim)
    if move_profile.std_distance > _STD_EPS:
        z_distance: float | None = (
            distance - move_profile.mean_distance
        ) / move_profile.std_distance
    else:
        z_distance = None

    doc_support = move_profile.document_support
    confidence = (
        min(1.0, doc_support / profile.min_support) if doc_support > 0 else 0.0
    )
    sufficient_support = doc_support >= profile.min_support

    return RegisterFitAssessment(
        node_id=node_id,
        genre=profile.genre,
        move=move,
        level=level,
        distance=distance,
        z_distance=z_distance,
        confidence=confidence,
        document_support=doc_support,
        sufficient_support=sufficient_support,
    )


def emit_register_signal(
    assessment: RegisterFitAssessment,
    *,
    computed_at: str,
    flags: Mapping[str, SignalFlag] | None = None,
    layer: str = "provisional",
    method_ref: str = METHOD_REF,
    require_sufficient_support: bool = True,
) -> Signal | None:
    """Emit a G-06-gated ``register_fit`` ``Signal`` or ``None`` when suppressed.

    Defaults ``flags`` to ``default_flags()`` (where ``register_fit`` is
    ``enabled=False`` until gate G-06 passes, invariant I6).
    """
    if not isinstance(assessment, RegisterFitAssessment):
        raise TypeError(
            "assessment must be a RegisterFitAssessment, "
            f"got {type(assessment).__name__}"
        )
    _require_non_empty_str("computed_at", computed_at)
    if layer not in LAYERS:
        raise ValueError(f"layer must be one of {LAYERS}, got {layer!r}")
    _require_non_empty_str("method_ref", method_ref)
    if not isinstance(require_sufficient_support, bool):
        raise ValueError("require_sufficient_support must be a bool")

    active_flags = default_flags() if flags is None else flags
    flag = active_flags.get("register_fit")
    if flag is None or not flag.enabled:
        return None
    if require_sufficient_support and not assessment.sufficient_support:
        return None

    return Signal(
        node_id=assessment.node_id,
        level=assessment.level,
        kind="register_fit",
        value={
            "genre": assessment.genre,
            "move": assessment.move,
            "distance": assessment.distance,
            "z_distance": assessment.z_distance,
            "document_support": assessment.document_support,
            "sufficient_support": assessment.sufficient_support,
        },
        confidence=assessment.confidence,
        method_ref=method_ref,
        layer=layer,
        computed_at=computed_at,
    )
