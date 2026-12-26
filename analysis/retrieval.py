"""SP-02 fast layer: same-level candidate evidence retrieval by cosine.

unwired by design until SP-01 claims are embedded via EM-02/SV-02 and SP-03 consumes the candidates
Ranks the document's other sentences and linked source items for each claim and keeps the top k;
no entailment, signal emission, embedding, ANN index or model is involved.
Residuals: Recall@5 (G-07) is not measured; scores are raw clipped cosine, not calibrated;
the corpus-scale bound is untested (synthetic vectors only).
Scale: one pass over evidence, time O(claims * evidence * d), memory O(claims * k + evidence ids).
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Iterable, Mapping

from analysis.support_signals import SupportLink
from service.normalize import NormalizationError
from service.vectors import CrossLevelError, LevelVector, cosine

_CHUNK_SIZE = 2048


def _try_import_numpy():
    try:
        import numpy as np  # noqa: PLC0415

        return np
    except ImportError:
        return None


def _require_id(name: str, value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name} must be a non-empty string')


@dataclass(frozen=True)
class EvidenceItem:
    node_id: str
    vector: LevelVector
    source: str  # "document" for the document's own sentences, else the linked source item id

    def __post_init__(self) -> None:
        _require_id('node_id', self.node_id)
        _require_id('source', self.source)
        if not isinstance(self.vector, LevelVector):
            raise TypeError('vector must be a LevelVector')


@dataclass(frozen=True)
class Candidate:
    claim_id: str
    evidence_id: str
    source: str
    score: float
    rank: int


def _retrieve_stdlib(
    claims: Mapping[str, LevelVector],
    evidence: Iterable[EvidenceItem],
    *,
    k: int,
    min_score: float | None,
    check_level,
) -> dict[str, list[Candidate]]:
    heaps: dict[str, list[tuple[float, int, EvidenceItem]]] = {c: [] for c in claims}
    seen: set[str] = set()
    for index, item in enumerate(evidence):
        if not isinstance(item, EvidenceItem):
            raise TypeError('evidence must be EvidenceItem')
        if item.node_id in seen:
            raise ValueError(f'duplicate evidence node_id: {item.node_id}')
        seen.add(item.node_id)
        check_level(item.vector)
        for claim_id, vector in claims.items():
            if claim_id == item.node_id:
                continue
            score = min(1.0, max(-1.0, cosine(vector, item.vector)))
            if min_score is not None and score < min_score:
                continue
            # Min-heap root is the weakest kept entry: lowest score, then latest input.
            entry = (score, -index, item)
            heap = heaps[claim_id]
            if len(heap) < k:
                heapq.heappush(heap, entry)
            elif entry[:2] > heap[0][:2]:
                heapq.heapreplace(heap, entry)

    result: dict[str, list[Candidate]] = {}
    for claim_id, heap in heaps.items():
        ordered = sorted(heap, key=lambda e: (-e[0], -e[1]))
        result[claim_id] = [
            Candidate(claim_id, item.node_id, item.source, min(1.0, max(0.0, score)), rank)
            for rank, (score, _, item) in enumerate(ordered, start=1)]
    return result


def _retrieve_numpy(
    np,
    claims: Mapping[str, LevelVector],
    evidence: Iterable[EvidenceItem],
    *,
    k: int,
    min_score: float | None,
    check_level,
) -> dict[str, list[Candidate]]:
    claim_ids = list(claims.keys())
    claim_vectors = [claims[cid] for cid in claim_ids]
    heaps: dict[str, list[tuple[float, int, EvidenceItem]]] = {c: [] for c in claim_ids}
    seen: set[str] = set()

    if not claim_ids:
        for item in evidence:
            if not isinstance(item, EvidenceItem):
                raise TypeError('evidence must be EvidenceItem')
            if item.node_id in seen:
                raise ValueError(f'duplicate evidence node_id: {item.node_id}')
            seen.add(item.node_id)
            check_level(item.vector)
        return {}

    dim: int | None = None
    claims_unit = None
    claim_zero_mask = None

    def _ensure_claims_unit() -> None:
        nonlocal dim, claims_unit, claim_zero_mask
        if claims_unit is not None:
            return
        dim = len(claim_vectors[0].values)
        for vec in claim_vectors[1:]:
            if len(vec.values) != dim:
                raise ValueError('Vector dimensions must match')
        claims_mat = np.asarray([vec.values for vec in claim_vectors], dtype=np.float64)
        scales = np.max(np.abs(claims_mat), axis=1, keepdims=True)
        claim_zero_mask = scales[:, 0] == 0.0
        safe_scales = np.where(scales == 0.0, 1.0, scales)
        scaled = claims_mat / safe_scales
        norms = np.linalg.norm(scaled, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        claims_unit = scaled / safe_norms

    def _flush_chunk(chunk: list[tuple[int, EvidenceItem]]) -> None:
        _ensure_claims_unit()
        for _, item in chunk:
            if len(item.vector.values) != dim:
                raise ValueError('Vector dimensions must match')
        ev_mat = np.asarray([item.vector.values for _, item in chunk], dtype=np.float64)
        ev_scales = np.max(np.abs(ev_mat), axis=1, keepdims=True)
        ev_zero_mask = ev_scales[:, 0] == 0.0
        safe_ev_scales = np.where(ev_scales == 0.0, 1.0, ev_scales)
        ev_scaled = ev_mat / safe_ev_scales
        ev_norms = np.linalg.norm(ev_scaled, axis=1, keepdims=True)
        safe_ev_norms = np.where(ev_norms == 0.0, 1.0, ev_norms)
        ev_unit = ev_scaled / safe_ev_norms

        if bool(np.any(claim_zero_mask)):
            for i, is_zero in enumerate(claim_zero_mask):
                if is_zero:
                    cid = claim_ids[i]
                    if any(item.node_id != cid for _, item in chunk):
                        raise NormalizationError('Cannot normalize a zero vector')
        if bool(np.any(ev_zero_mask)):
            for j, is_zero in enumerate(ev_zero_mask):
                if is_zero:
                    eid = chunk[j][1].node_id
                    if any(cid != eid for cid in claim_ids):
                        raise NormalizationError('Cannot normalize a zero vector')

        scores = np.clip(claims_unit @ ev_unit.T, -1.0, 1.0)
        ev_id_to_local = {item.node_id: local_j for local_j, (_, item) in enumerate(chunk)}
        tie_tol = 1e-11

        for i, claim_id in enumerate(claim_ids):
            claim_vec = claim_vectors[i]
            row = scores[i]
            self_j = ev_id_to_local.get(claim_id)
            if self_j is not None:
                row[self_j] = -np.inf
            if min_score is not None:
                row[row < (min_score - tie_tol)] = -np.inf
            order = np.argsort(-row, kind='stable')
            sorted_scores = row[order]
            finite_mask = np.isfinite(sorted_scores)
            n_finite = int(np.count_nonzero(finite_mask))
            if n_finite == 0:
                continue

            top_n = min(k, n_finite)
            kth_score = float(sorted_scores[top_n - 1])
            # Include any items within tie_tol of the k-th boundary.
            border_n = top_n
            while border_n < n_finite and (kth_score - float(sorted_scores[border_n])) <= tie_tol:
                border_n += 1

            has_near_tie = border_n > top_n
            if not has_near_tie and top_n > 1:
                diffs = sorted_scores[: top_n - 1] - sorted_scores[1:top_n]
                has_near_tie = bool(np.any(diffs <= tie_tol))
            if not has_near_tie and min_score is not None:
                has_near_tie = bool(
                    np.any(np.abs(sorted_scores[:border_n] - min_score) <= tie_tol)
                )

            heap = heaps[claim_id]
            for pos in range(border_n):
                local_j = int(order[pos])
                ev_index, item = chunk[local_j]
                if has_near_tie:
                    sc = min(1.0, max(-1.0, cosine(claim_vec, item.vector)))
                    if min_score is not None and sc < min_score:
                        continue
                else:
                    sc = float(sorted_scores[pos])
                entry = (sc, -ev_index, item)
                if len(heap) < k:
                    heapq.heappush(heap, entry)
                elif entry[:2] > heap[0][:2]:
                    heapq.heapreplace(heap, entry)

    chunk: list[tuple[int, EvidenceItem]] = []
    for index, item in enumerate(evidence):
        if not isinstance(item, EvidenceItem):
            raise TypeError('evidence must be EvidenceItem')
        if item.node_id in seen:
            raise ValueError(f'duplicate evidence node_id: {item.node_id}')
        seen.add(item.node_id)
        check_level(item.vector)
        chunk.append((index, item))
        if len(chunk) >= _CHUNK_SIZE:
            _flush_chunk(chunk)
            chunk.clear()
    if chunk:
        _flush_chunk(chunk)

    result: dict[str, list[Candidate]] = {}
    for claim_id, heap in heaps.items():
        ordered = sorted(heap, key=lambda e: (-e[0], -e[1]))
        result[claim_id] = [
            Candidate(claim_id, item.node_id, item.source, min(1.0, max(0.0, score)), rank)
            for rank, (score, _, item) in enumerate(ordered, start=1)]
    return result


def retrieve_candidates(claims: Mapping[str, LevelVector],
                        evidence: Iterable[EvidenceItem], *,
                        k: int = 5,
                        min_score: float | None = None,
                        _use_numpy: bool | None = None) -> dict[str, list[Candidate]]:
    """Return the top-k same-level evidence per claim, ranked by cosine (ties: input order)."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError('k must be an int >= 1')
    if min_score is not None:
        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not math.isfinite(min_score)
        ):
            raise ValueError('min_score must be a finite number or None')
    level = None

    def check_level(vector: LevelVector) -> None:
        nonlocal level
        if level is None:
            level = vector.level
        elif vector.level is not level:
            raise CrossLevelError(f'Cannot compare {level.name} with {vector.level.name}')

    for claim_id, vector in claims.items():
        _require_id('claim id', claim_id)
        if not isinstance(vector, LevelVector):
            raise TypeError('claim vector must be a LevelVector')
        check_level(vector)

    if _use_numpy is False:
        np = None
    elif _use_numpy is True:
        import numpy as np  # noqa: PLC0415
    else:
        np = _try_import_numpy()

    if np is not None:
        return _retrieve_numpy(
            np, claims, evidence, k=k, min_score=min_score, check_level=check_level
        )
    return _retrieve_stdlib(
        claims, evidence, k=k, min_score=min_score, check_level=check_level
    )


def to_support_links(candidates: Mapping[str, list[Candidate]]) -> list[SupportLink]:
    """Flatten candidates to SupportLinks in claim then rank order."""
    return [SupportLink(c.claim_id, c.evidence_id, c.score)
            for claim_list in candidates.values()
            for c in sorted(claim_list, key=lambda c: c.rank)]
