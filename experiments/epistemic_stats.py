"""Statistics of the epistemic dimensions pilot in plain numpy (EP-01, EP-09); caller ``python -m experiments.epistemic_dims``."""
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


def bootstrap_cross(columns, doc, draws) -> np.ndarray:
    """Spearman matrix of all columns per draw of whole documents: (draws, columns, columns).

    The same resample serves every pair of columns, so largest values and differences can be taken inside
    each draw. Equals ``bootstrap_spearman`` pair by pair; holds one weighted rank matrix at a time."""
    index = [np.unique(c, return_inverse=True) for c in np.asarray(columns).T]
    out = np.empty((len(draws), len(index), len(index)))
    with np.errstate(invalid='ignore', divide='ignore'):
        for i, drawn in enumerate(draws):
            w = np.bincount(drawn, minlength=draws.shape[1]).astype(float)[doc]
            r = np.column_stack([_weighted_ranks(inv, len(v), w) for v, inv in index])
            r -= w @ r / w.sum()
            square = (r * w[:, None]).T @ r
            norm = np.sqrt(np.diag(square))
            out[i] = square / np.outer(norm, norm)
    return out


def interval(values) -> tuple[float, float]:
    if np.isnan(values).all():
        return float('nan'), float('nan')
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def spearman_columns(x, y) -> np.ndarray:
    """Spearman of every column of ``x`` (rows of the result) with every column of ``y``."""
    def unit(a):
        r = np.column_stack([ranks(c) for c in np.asarray(a).T])
        r -= r.mean(axis=0)
        norm = np.sqrt((r * r).sum(axis=0))
        return r / np.where(norm > 0, norm, np.nan)
    return unit(x).T @ unit(y)


def signed_summary(values) -> dict:
    """Mean and 2.5 / 97.5 percentiles of a signed null or floor, and its mean absolute value."""
    low, high = interval(values)
    return {'mean': float(np.mean(values)), 'low': low, 'high': high,
            'mean_abs': float(np.mean(np.abs(values))), 'draws': len(values)}


def _wins(x, pos, neg, doc, n_docs):
    """Per pair of documents (a, b): how often a ``pos`` unit of a scores above a ``neg`` unit of b."""
    p, dp, wins = x[pos], doc[pos], np.zeros((n_docs, n_docs))
    for b in np.unique(doc[neg]):
        ref = np.sort(x[neg & (doc == b)])
        above = (np.searchsorted(ref, p, 'left') + np.searchsorted(ref, p, 'right')) / 2
        wins[:, b] = np.bincount(dp, weights=above, minlength=n_docs)
    return wins


def auc_report(x, pos, neg, doc, area, draws, least: int = 30) -> tuple[dict, np.ndarray]:
    """Probability that a ``pos`` unit scores above a ``neg`` unit (ties half), and its bootstrap draws.

    ``area``: area number per document. The interval resamples whole documents. The lowest area and
    document are taken where both groups have at least ``least`` units; nan when there is none.
    ``within_document`` compares only units of the same document, pooled over documents, with its interval."""
    n_docs = len(area)
    wins = _wins(x, pos, neg, doc, n_docs)
    p, n = (np.bincount(doc[g], minlength=n_docs).astype(float) for g in (pos, neg))
    with np.errstate(invalid='ignore', divide='ignore'):
        c = np.stack([np.bincount(d, minlength=n_docs) for d in draws]).astype(float)
        boot = ((c @ wins) * c).sum(axis=1) / ((c @ p) * (c @ n))
        pairs = p * n
        each = np.diag(wins) / pairs
        big = (p >= least) & (n >= least)
        areas = {}
        for a in np.unique(area):
            at = area == a
            if p[at].sum() >= least and n[at].sum() >= least:
                areas[int(a)] = float(wins[np.ix_(at, at)].sum() / (p[at].sum() * n[at].sum()))
        report = {'auc': float(wins.sum() / (p.sum() * n.sum())), 'ci': interval(boot),
                  'n': int(p.sum()), 'n_reference': int(n.sum()),
                  'lowest_area': min(areas.values(), default=float('nan')), 'areas_counted': len(areas),
                  'lowest_document': float(each[big].min()) if big.any() else float('nan'),
                  'documents_counted': int(big.sum()),
                  'within_document': float(np.diag(wins).sum() / pairs.sum()),
                  'within_document_ci': interval((c @ np.diag(wins)) / (c @ pairs))}
    return report, boot


def within_auc(x, pos, neg, doc, draws, stratum=None) -> tuple[float, np.ndarray]:
    """``within_document`` of ``auc_report`` alone, with its bootstrap draws: pairs of one document, pooled.

    ``stratum``: a number per unit (EP-21: its length class); only pairs of one document and one stratum then count."""
    n_docs = draws.shape[1]
    wins, pairs = np.zeros(n_docs), np.zeros(n_docs)
    for d in np.unique(doc[pos]):
        at = np.flatnonzero(doc == d)
        for s in (None,) if stratum is None else np.unique(stratum[at]):
            part = at if s is None else at[stratum[at] == s]
            ref, mine = np.sort(x[part[neg[part]]]), x[part[pos[part]]]
            wins[d] += (np.searchsorted(ref, mine, 'left') + np.searchsorted(ref, mine, 'right')).sum() / 2
            pairs[d] += len(ref) * len(mine)
    with np.errstate(invalid='ignore', divide='ignore'):
        return float(wins.sum() / pairs.sum()), wins[draws].sum(axis=1) / pairs[draws].sum(axis=1)


def residual(x, covariates, doc) -> np.ndarray:
    """What is left of ``x`` after least squares on the covariates and one constant per document."""
    count = np.bincount(doc)
    def centre(v):
        return v - (np.bincount(doc, weights=v) / np.maximum(count, 1))[doc]
    y = centre(np.asarray(x, float))
    A = np.column_stack([centre(np.asarray(c, float)) for c in np.asarray(covariates).T])
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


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
