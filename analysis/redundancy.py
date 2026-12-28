"""RD-01 fast-layer redundancy candidates: within-level similarity across sections.

Uses lazy-imported NumPy for vectorized overflow-safe L2 normalization and
blocked cosine similarity pre-filtering when available (refining candidate pairs
with exact ``service.vectors.cosine`` for bit-for-bit parity with stdlib across
block boundaries), falling back to pure stdlib over ``service.vectors`` when
NumPy is absent or when eligible units have mixed vector dimensions.

Scale: O(n * d) matrix memory for normalized active units plus O(min(n, 512) * n)
per similarity block (blocked upper-triangle matmul); candidate collection uses
O(limit) memory with a limit, else O(pairs). Per-document only; no corpus is
held. Zero top-level numpy/torch/transformers imports and zero network calls (I9).
Residual: synthetic multi-block parity (1,200 units) and 2,000-unit scale (dim=16)
are verified; real corpus-scale embeddings remain untested.
"""

from collections import Counter
from dataclasses import dataclass
import heapq
import itertools
from numbers import Real
from typing import Iterable

from service.normalize import NormalizationError
from service.vectors import CrossLevelError, LevelVector, cosine, dot, normalized

_BLOCK_SIZE = 512
_TIE_TOL = 1e-9


def _try_import_numpy():
    try:
        import numpy as np  # noqa: PLC0415

        return np
    except ImportError:  # pragma: no cover - exercised via mock in tests
        return None


@dataclass(frozen=True)
class Unit:
    node_id: str
    section_id: str
    index: int
    vector: LevelVector

    def __post_init__(self):
        for name in ('node_id', 'section_id'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f'{name} must be a non-empty string')
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise ValueError('index must be an int >= 0')
        if not isinstance(self.vector, LevelVector):
            raise TypeError('vector must be a LevelVector')


@dataclass(frozen=True)
class RedundantPair:
    first: str
    second: str
    first_section: str
    second_section: str
    score: float


def _participating_units(items: list[Unit]) -> list[Unit]:
    """Return sorted units that belong to at least one eligible pair in O(n)."""
    n = len(items)
    if n < 2:
        return []
    sec_counts = Counter(u.section_id for u in items)
    if len(sec_counts) < 2:
        return []
    active: list[Unit] = []
    for i, u in enumerate(items):
        other = n - sec_counts[u.section_id]
        if i > 0 and items[i - 1].index == u.index - 1 and items[i - 1].section_id != u.section_id:
            other -= 1
        if i + 1 < n and items[i + 1].index == u.index + 1 and items[i + 1].section_id != u.section_id:
            other -= 1
        if other > 0:
            active.append(u)
    return active


def _stdlib_candidates(items: list[Unit], threshold: float):
    normed = [normalized(u.vector) for u in items]
    for (i, a), (j, b) in itertools.combinations(enumerate(items), 2):
        if a.section_id == b.section_id or b.index - a.index == 1:
            continue
        score = dot(normed[i], normed[j])
        if score >= threshold:
            yield (-score, a.index, b.index), RedundantPair(
                a.node_id, b.node_id, a.section_id, b.section_id, score)


def _numpy_candidates(active: list[Unit], threshold: float, np_mod):
    m = len(active)
    mat = np_mod.asarray([u.vector.values for u in active], dtype=np_mod.float64)
    # Overflow/underflow-safe L2 normalization matching service.normalize.l2_normalize.
    scales = np_mod.max(np_mod.abs(mat), axis=1, keepdims=True)
    if np_mod.any(scales == 0.0):
        raise NormalizationError('Cannot normalize a zero vector')
    scaled = mat / scales
    norms = np_mod.linalg.norm(scaled, axis=1, keepdims=True)
    unit_mat = scaled / norms

    indices = np_mod.fromiter((u.index for u in active), dtype=np_mod.int64, count=m)
    sec_map: dict[str, int] = {}
    sec_ids = np_mod.empty(m, dtype=np_mod.int64)
    for idx, u in enumerate(active):
        sid = sec_map.get(u.section_id)
        if sid is None:
            sid = len(sec_map)
            sec_map[u.section_id] = sid
        sec_ids[idx] = sid

    prefilter_threshold = threshold - _TIE_TOL
    for i0 in range(0, m, _BLOCK_SIZE):
        i1 = min(i0 + _BLOCK_SIZE, m)
        block = unit_mat[i0:i1] @ unit_mat[i0:].T
        row_pos = np_mod.arange(i0, i1)[:, None]
        col_pos = np_mod.arange(i0, m)[None, :]
        mask = (
            (block >= prefilter_threshold)
            & (col_pos > row_pos)
            & (sec_ids[i0:i1, None] != sec_ids[None, i0:])
            & ((indices[None, i0:] - indices[i0:i1, None]) != 1)
        )
        rows, cols = np_mod.nonzero(mask)
        for r, c in zip(rows.tolist(), cols.tolist()):
            a = active[i0 + r]
            b = active[i0 + c]
            score = cosine(a.vector, b.vector)
            if score >= threshold:
                yield (-score, a.index, b.index), RedundantPair(
                    a.node_id, b.node_id, a.section_id, b.section_id, score)


def redundant_pairs(units: Iterable[Unit], *, threshold: float = 0.9,
                    limit: int | None = None,
                    _use_numpy: bool | None = None) -> tuple[RedundantPair, ...]:
    """Return cross-section pairs with cosine >= threshold, adjacent indices excluded."""
    if (isinstance(threshold, bool) or not isinstance(threshold, Real)
            or not -1 < threshold <= 1):
        raise ValueError('threshold must be a real number in (-1, 1]')
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)
                              or limit < 1):
        raise ValueError('limit must be None or an int >= 1')
    items = list(units)
    for unit in items:
        if not isinstance(unit, Unit):
            raise TypeError('units must be Unit instances')
    if len({u.node_id for u in items}) != len(items):
        raise ValueError('duplicate node_id')
    if len({u.index for u in items}) != len(items):
        raise ValueError('duplicate index')
    levels = {u.vector.level for u in items}
    if len(levels) > 1:
        raise CrossLevelError('units must share one level')
    items.sort(key=lambda u: u.index)

    active = _participating_units(items)
    if len(active) < 2:
        return ()

    if _use_numpy is False:
        np_mod = None
    else:
        np_mod = _try_import_numpy()
        if _use_numpy is True and np_mod is None:
            raise RuntimeError('NumPy is required when _use_numpy=True')

    use_numpy = np_mod is not None and len({len(u.vector.values) for u in active}) == 1
    candidates = (_numpy_candidates(active, float(threshold), np_mod) if use_numpy
                  else _stdlib_candidates(active, threshold))

    key = lambda item: item[0]
    found = (heapq.nsmallest(limit, candidates, key=key) if limit is not None
             else sorted(candidates, key=key))
    return tuple(pair for _, pair in found)
