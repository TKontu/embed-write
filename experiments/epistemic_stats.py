"""EP-01 pilot statistics in plain numpy; caller ``python -m experiments.epistemic_dims``."""
from __future__ import annotations

import numpy as np


def ranks(x) -> np.ndarray:
    """1-based ranks, ties get their mean rank."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return (end - (counts - 1) / 2)[inverse]


def pearson(x, y) -> float:
    x, y = np.asarray(x, float) - np.mean(x), np.asarray(y, float) - np.mean(y)
    norm = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / norm) if norm > 0 else float('nan')


def spearman(x, y) -> float:
    return pearson(ranks(x), ranks(y))


def document_draws(n_docs: int, draws: int, seed: int) -> np.ndarray:
    """``draws`` rows of ``n_docs`` document numbers sampled with replacement."""
    return np.random.default_rng(seed).integers(0, n_docs, size=(draws, n_docs))


def _weighted_ranks(inverse, n_values, w):
    mass = np.bincount(inverse, weights=w, minlength=n_values)
    return (np.cumsum(mass) - (mass - 1) / 2)[inverse]


def bootstrap_spearman(x, y, doc, draws) -> np.ndarray:
    """Spearman per draw; whole documents are resampled and ranks are recomputed each time.

    A document drawn k times has its units counted k times (integer weights), which equals an
    explicit resample."""
    xi, yi = (np.unique(v, return_inverse=True) for v in (x, y))
    out = np.empty(len(draws))
    for i, drawn in enumerate(draws):
        w = np.bincount(drawn, minlength=draws.shape[1]).astype(float)[doc]
        a = _weighted_ranks(xi[1], len(xi[0]), w)
        b = _weighted_ranks(yi[1], len(yi[0]), w)
        total = w.sum()
        if not total:
            out[i] = np.nan
            continue
        a, b = a - (w @ a) / total, b - (w @ b) / total
        norm = np.sqrt((w @ (a * a)) * (w @ (b * b)))
        out[i] = (w * a) @ b / norm if norm > 0 else np.nan
    return out


def bootstrap_mean(x, doc, draws) -> np.ndarray:
    """Mean over units per draw of whole documents."""
    n = draws.shape[1]
    total, count = np.bincount(doc, weights=x, minlength=n), np.bincount(doc, minlength=n)
    return total[draws].sum(axis=1) / count[draws].sum(axis=1)


def interval(values) -> tuple[float, float]:
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def per_document(x, y, doc) -> np.ndarray:
    """Spearman inside each document; nan where a score is constant there."""
    return np.array([spearman(x[doc == d], y[doc == d]) for d in np.unique(doc)])


def grouped_r2(X, y, doc, folds: int = 5, seed: int = 0) -> float:
    """Out-of-fold R2 of least squares with intercept; a document is never split across folds."""
    docs = np.random.default_rng(seed).permutation(np.unique(doc))
    fold = np.empty(int(docs.max()) + 1, int)
    fold[docs] = np.arange(len(docs)) % folds
    A = np.column_stack([np.ones(len(X)), X])
    sse = sst = 0.0
    for f in range(folds):
        test = fold[doc] == f
        beta = np.linalg.lstsq(A[~test], y[~test], rcond=None)[0]
        sse += float(((y[test] - A[test] @ beta) ** 2).sum())
        sst += float(((y[test] - y[~test].mean()) ** 2).sum())
    return 1 - sse / sst
