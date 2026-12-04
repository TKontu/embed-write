"""Method D of the epistemic dimensions: concept directions from contrast pairs (EP-01, EP-09).

Caller: ``python -m experiments.epistemic_dims`` (experiment code, not product code).

A direction is the normalised mean of (high - low) over the pairs of one dimension; a unit's score
is the dot product of its normalised embedding with it. Pair counts are in the hundreds, so all
pair vectors are held in memory. Nothing here reads the corpus.
"""
from __future__ import annotations

import numpy as np

SEEDS = 20


def direction(diffs) -> np.ndarray:
    mean = np.asarray(diffs, float).mean(axis=0)
    norm = np.linalg.norm(mean)
    if not norm:
        raise ValueError('contrast pairs cancel out; no direction')
    return mean / norm


def split_halves(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    return order[:n // 2], order[n // 2:]


def split_half_cosines(diffs, seeds: int = SEEDS) -> list[float]:
    out = []
    for s in range(seeds):
        a, b = split_halves(len(diffs), s)
        out.append(float(direction(diffs[a]) @ direction(diffs[b])))
    return out


def _flip(n, seed):
    """Balanced random signs: a shuffled pole for half of the pairs."""
    signs = np.ones(n)
    signs[np.random.default_rng(10_000 + seed).permutation(n)[:n // 2]] = -1
    return signs[:, None]


def shuffled_direction(diffs, seed: int) -> np.ndarray:
    return direction(diffs * _flip(len(diffs), seed))


def shuffled_directions(diffs, draws: int) -> np.ndarray:
    """``draws`` directions, each with the poles of a random half of the pairs swapped."""
    return np.stack([shuffled_direction(diffs, s) for s in range(draws)])


def random_directions(dims: int, draws: int, seed: int) -> np.ndarray:
    """``draws`` unit vectors, uniform on the sphere."""
    v = np.random.default_rng(seed).normal(size=(draws, dims))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def leakage_matrix(diffs: dict) -> list[list[float]]:
    """Row: pairs of one dimension; column: direction of one dimension.

    Share of the pairs whose high text projects above the low text. 0.5 is no leak, 0 and 1 a full
    one; the diagonal is in-sample."""
    directions = [direction(d) for d in diffs.values()]
    return [[float((pairs @ d > 0).mean()) for d in directions] for pairs in diffs.values()]


def held_out(high, low, writers) -> dict[str, float]:
    """{held-out writer: share of its pairs where high projects above low}."""
    diffs = np.asarray(high) - np.asarray(low)
    return {str(w): float((diffs[writers == w] @ direction(diffs[writers != w]) > 0).mean())
            for w in np.unique(writers)}


def held_out_null(high, low, writers, seeds: int = SEEDS) -> float:
    """Mean held-out share when the training poles are shuffled."""
    diffs = np.asarray(high) - np.asarray(low)
    return float(np.mean([(diffs[writers == w] @ shuffled_direction(diffs[writers != w], s) > 0).mean()
                          for w in np.unique(writers) for s in range(seeds)]))


def marker_pairs(high_scores, low_scores) -> dict:
    """How often the marker score ranks the high text above the low one; ties are separate."""
    gap = np.asarray(high_scores, float) - np.asarray(low_scores, float)
    return {'n': len(gap), 'wins': float((gap > 0).mean()), 'ties': float((gap == 0).mean()),
            'losses': float((gap < 0).mean())}
