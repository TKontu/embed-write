"""Source selection per planned move (todo-07 AD-02).

Architecture §5.11: for each move, retrieve the relevant source items (§5.1 first-class objects).
Moves are plain caller-supplied ``MoveRequest`` rows; the pattern model (AD-01, G-01) does not exist
yet. Pure stdlib, local only (I9).

``select_sources`` consumes the items in a single pass and keeps, per move, a top-k heap of
(score, position, id) plus the list of item ids; item contents are not retained. Memory is
O(len(requests) * k) heap entries plus the id list; time is O(len(requests) * items) score calls.

``lexical_score`` is the deterministic offline default scorer until an embedding scorer is chosen
(G-03).

Unwired by design until AD-03 (per-move generation), which consumes ``MoveSelection`` to choose
items and the ids it links sentences to; AD-04 ``check_grounding`` verifies those links.
"""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from service.source_items import SourceItem

_TOKEN = re.compile(r"\w+")


@dataclass(frozen=True)
class MoveRequest:
    move: str
    query: str


@dataclass(frozen=True)
class Selected:
    item_id: str
    score: float


@dataclass(frozen=True)
class MoveSelection:
    move: str
    selected: tuple[Selected, ...]


@dataclass(frozen=True)
class SelectionReport:
    moves: tuple[MoveSelection, ...]
    unused_ids: tuple[str, ...]

    @property
    def empty_moves(self) -> tuple[str, ...]:
        return tuple(m.move for m in self.moves if not m.selected)


def select_sources(
    requests: Sequence[MoveRequest],
    items: Iterable[SourceItem],
    score: Callable[[str, SourceItem], float],
    *,
    k: int = 5,
    min_score: float = 0.0,
    coverage_penalty: float = 0.0,
) -> SelectionReport:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if isinstance(coverage_penalty, bool) or not isinstance(coverage_penalty, (int, float)):
        raise TypeError(
            f"coverage_penalty must be a real number, got {type(coverage_penalty).__name__}"
        )
    coverage_penalty = float(coverage_penalty)
    if not math.isfinite(coverage_penalty) or coverage_penalty < 0.0:
        raise ValueError(f"coverage_penalty must be finite and >= 0.0, got {coverage_penalty!r}")

    requests = list(requests)
    seen_moves: set[str] = set()
    for req in requests:
        if not isinstance(req, MoveRequest):
            raise TypeError(f"request must be MoveRequest, got {type(req).__name__}")
        if not isinstance(req.move, str) or not req.move.strip():
            raise ValueError("move name must be a non-empty string")
        if not isinstance(req.query, str) or not req.query.strip():
            raise ValueError(f"move {req.move!r}: query must be a non-empty string")
        if req.move in seen_moves:
            raise ValueError(f"duplicate move name {req.move!r}")
        seen_moves.add(req.move)

    # Min-heap per move of (raw_score, -position, id): the root is the weakest kept entry, and among
    # equal scores the latest item is evicted first, so ties keep first appearance.
    # When coverage_penalty == 0.0, each heap holds at most k entries (O(len(requests) * k)).
    # When coverage_penalty > 0.0, move m can have at most m * k items penalized by earlier moves, so
    # keeping top (m + 1) * k candidates per move is exact while bounding memory to O(len(requests)^2 * k).
    capacities = (
        [(idx + 1) * k for idx in range(len(requests))]
        if coverage_penalty > 0.0
        else [k] * len(requests)
    )
    heaps: list[list[tuple[float, int, str]]] = [[] for _ in requests]
    ids: list[str] = []
    id_set: set[str] = set()
    for pos, it in enumerate(items):
        if not isinstance(it, SourceItem):
            raise TypeError(f"item must be SourceItem, got {type(it).__name__}")
        if it.id in id_set:
            raise ValueError(f"duplicate item id {it.id!r}")
        id_set.add(it.id)
        ids.append(it.id)
        for req, heap, cap in zip(requests, heaps, capacities):
            s = float(score(req.query, it))
            if not math.isfinite(s):
                raise ValueError(f"non-finite score {s!r} for move {req.move!r}, item {it.id!r}")
            if s < min_score:
                continue
            entry = (s, -pos, it.id)
            if len(heap) < cap:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)

    moves = []
    used: set[str] = set()
    if coverage_penalty == 0.0:
        for req, heap in zip(requests, heaps):
            ordered = sorted(heap, key=lambda e: (-e[0], -e[1]))
            used.update(e[2] for e in ordered)
            moves.append(MoveSelection(req.move, tuple(Selected(e[2], e[0]) for e in ordered)))
    else:
        selected_counts: dict[str, int] = {}
        for req, heap in zip(requests, heaps):
            ordered = sorted(
                heap,
                key=lambda e: (
                    -(e[0] - coverage_penalty * selected_counts.get(e[2], 0)),
                    -e[0],
                    -e[1],
                ),
            )[:k]
            for entry in ordered:
                selected_counts[entry[2]] = selected_counts.get(entry[2], 0) + 1
                used.add(entry[2])
            moves.append(MoveSelection(req.move, tuple(Selected(e[2], e[0]) for e in ordered)))
    return SelectionReport(tuple(moves), tuple(i for i in ids if i not in used))


def lexical_score(query: str, item: SourceItem) -> float:
    q = set(_TOKEN.findall(query.lower()))
    if not q:
        return 0.0
    c = set(_TOKEN.findall(item.content.lower()))
    return len(q & c) / len(q)


def _validate_vector(name: str, key: str, raw: object, expected_dim: int | None) -> tuple[tuple[float, ...], float, int]:
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise ValueError(f"{name}[{key!r}] must be a numeric sequence, got {type(raw).__name__}")
    if len(raw) == 0:
        raise ValueError(f"{name}[{key!r}] must be non-empty")
    if expected_dim is not None and len(raw) != expected_dim:
        raise ValueError(
            f"{name}[{key!r}] dimension {len(raw)} does not match expected {expected_dim}"
        )
    vals: list[float] = []
    for idx, elem in enumerate(raw):
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            raise ValueError(
                f"{name}[{key!r}][{idx}] must be a finite int/float (not bool), got {type(elem).__name__}"
            )
        fval = float(elem)
        if not math.isfinite(fval):
            raise ValueError(f"{name}[{key!r}][{idx}] must be finite, got {elem!r}")
        vals.append(fval)
    vec = tuple(vals)
    norm = math.sqrt(math.fsum(x * x for x in vec))
    return vec, norm, len(vec)


def make_embedding_scorer(
    query_vectors: Mapping[str, Sequence[float]],
    item_vectors: Mapping[str, Sequence[float]],
) -> Callable[[str, SourceItem], float]:
    """Build a pure-stdlib cosine-similarity scorer for ``select_sources`` (AD-02, I9).

    Pre-validates all query and item vectors (non-empty, matching dimensions, finite
    non-bool numbers) and precomputes L2 norms. Returns ``0.0`` when either vector has
    zero norm, and raises ``KeyError`` if a query or item id is missing at scoring time.
    """
    if not isinstance(query_vectors, Mapping):
        raise TypeError(f"query_vectors must be a Mapping, got {type(query_vectors).__name__}")
    if not isinstance(item_vectors, Mapping):
        raise TypeError(f"item_vectors must be a Mapping, got {type(item_vectors).__name__}")

    expected_dim: int | None = None
    validated_queries: dict[str, tuple[tuple[float, ...], float]] = {}
    for q_key, raw_vec in query_vectors.items():
        if not isinstance(q_key, str):
            raise TypeError(f"query_vectors key must be str, got {type(q_key).__name__}")
        vec, norm, expected_dim = _validate_vector("query_vectors", q_key, raw_vec, expected_dim)
        validated_queries[q_key] = (vec, norm)

    validated_items: dict[str, tuple[tuple[float, ...], float]] = {}
    for i_key, raw_vec in item_vectors.items():
        if not isinstance(i_key, str):
            raise TypeError(f"item_vectors key must be str, got {type(i_key).__name__}")
        vec, norm, expected_dim = _validate_vector("item_vectors", i_key, raw_vec, expected_dim)
        validated_items[i_key] = (vec, norm)

    def _score(query: str, item: SourceItem) -> float:
        if not isinstance(item, SourceItem):
            raise TypeError(f"item must be SourceItem, got {type(item).__name__}")
        if query not in validated_queries:
            raise KeyError(f"missing query vector for {query!r}")
        if item.id not in validated_items:
            raise KeyError(f"missing item vector for {item.id!r}")
        q_vec, q_norm = validated_queries[query]
        i_vec, i_norm = validated_items[item.id]
        if q_norm == 0.0 or i_norm == 0.0:
            return 0.0
        dot = math.fsum(a * b for a, b in zip(q_vec, i_vec))
        cos = dot / (q_norm * i_norm)
        if cos > 1.0:
            return 1.0
        if cos < -1.0:
            return -1.0
        return float(cos)

    return _score
