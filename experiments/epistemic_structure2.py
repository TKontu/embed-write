"""EP-25 (EP-14 part 2a): a structure check whose sensitivity is known before it is used.

Caller: ``python -m experiments.epistemic_structure2 CMD`` (experiment code, not product code; every number
is LLM-built). Four judged dimensions (``DIMS``). Commands, in order:

``directions``  the four headline directions from stored pair vectors (no embedding).
``properties``  scores of the units on the directions, in a space (``document``: centred on documents;
                ``length``: also log word count regressed out inside documents; ``section``: centred on
                sections, with the autocorrelation before and after). From the scores it keeps only what
                surrogates need: correlation, smooth marginals, document sizes, autocorrelation at lags
                1 to 20 and log word count with its correlations. No figure of any detector is computed.
``tune``        candidate detectors on surrogates of the tuning seeds (family 1): their false alarms
                against three references and on clouds without groups, and their power on a small grid.
``bank``        unplanted surrogates (family 3): the reference draws of every figure, the calibrated
                bound, and the false alarm rate on fresh draws (family 4) and on clouds without groups
                that break the surrogate model (family 6).
``power``       planted groups in surrogates (family 5); resumable; ``power.json`` holds the table.
``refit``       a few planted cells read as part 2b would: properties and bank fitted again to the
                planted scores themselves (family 7).
``freeze``      hashes of code, rule, bounds, parameters, seeds, properties, bank, power table,
                directions, units, vectors, group masks and frame, to ``freeze.json``.
``run``         part 2b only: refuses without the freeze or when any of it differs. Unwired on the
                corpus by design until EP-14 part 2b; tested on synthetic files.

Nothing here is computed on the real scores beyond ``properties``: the rule is blind to them.

Memory: vectors are memory-mapped and read in blocks of ``PARAMS['block']``; at most one block is held
(``peak_vectors``), plus the four directions. Everything after the projection holds n x 5 numbers.
"""
from __future__ import annotations

if __name__ == '__main__':  # processes of one BLAS thread each; must precede numpy
    import os
    for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[_name] = '1'

import argparse
import hashlib
from functools import lru_cache
from itertools import combinations_with_replacement
import json
import multiprocessing
from pathlib import Path
from statistics import NormalDist
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_stats as es
from experiments import epistemic_structure as st

HERE = Path(__file__).resolve().parent
DIMS = ('general_particular', 'attribution_frame', 'prescriptive_descriptive', 'hedged_asserted')
M = len(DIMS)
SPACES = ('document', 'length', 'section')
LAGS = (1, 2, 3, 5, 10, 20)
PHI = (0.0, 0.5, 0.8, 0.95, 0.99)  # AR(1) parts of the surrogate process; 0 is the white part
FAMILY = {'tune': 1, 'tune_data': 2, 'bank': 3, 'check': 4, 'power': 5, 'clouds': 6, 'refit': 7, 'run': 8, 'fit': 9}
PARAMS = {
    'seed': 7250, 'block': 8192, 'subsample': 10000, 'restarts': 3, 'max_iter': 60, 'directions': 2000,
    'thin': 8, 'rotations': 999, 'bank_draws': 2000, 'check_draws': 1000, 'cloud_draws': 100, 'fit_draws': 6,
    'seeds': 20, 'run_seeds': 20, 'spread': 0.5, 'recall': 0.5, 'wrong': 0.2,
    'section_least': 5}
BOUNDS = {'correlation': 0.03, 'autocorrelation': 0.03, 'quantile': 0.06}
NOTHING, ONE, DISAGREE, GROUPS = 'nothing seen', 'seen by one figure only', 'figures disagree', 'groups'
READINGS = (GROUPS, DISAGREE, ONE, NOTHING)
NOT_APART, APART, APART_SHAPE, APART_VALLEY = ('not apart', 'apart', 'apart, shape beyond one cloud',
                                              'apart, with a valley')
ANCHOR_READINGS = (APART_VALLEY, APART_SHAPE, APART, NOT_APART)
SCOPES = {**{d: [f'dip:{j}', f'shape:{j}'] for j, d in enumerate(DIMS)}, 'joint': ['scan', 'valley', 'valley_scan']}
VALLEYS = {f'dip:{j}' for j in range(M)} | {'valley', 'valley_scan'}
RULE = {'figures': [f for v in SCOPES.values() for f in v], 'whole_alarm': 0.05, 'agree': 0.8,
        'anchor_alpha': 0.01, 'seen_share': 0.8}
RULE_TEXT = {
    'figures': 'Per dimension j: dip:j, the dip of the scores of j (a valley figure), and shape:j, skewness and '
        'kurtosis (Jarque-Bera form) of the residual of j on the other three in normal-score space (a shape '
        'figure). Together: scan, the largest Jarque-Bera value over 2,000 fixed directions of the whitened '
        'normal scores (a shape figure); valley, the dip along the axis of k-means with k = 2 on the whitened '
        'scores, fitted on a random subsample of one random half of '
        'the documents and read on the other, both ways, mean of the two (a valley figure); valley_scan, the same '
        'with the scan direction of one half read on the other (a valley figure). Larger is more.',
    'rank': 'p of a figure = (1 + bank draws at least as large) / (1 + bank draws), against the unplanted '
        'surrogates of the bank. A figure fires when p <= alpha.',
    'alpha': 'One alpha for every figure: the largest value at which at most whole_alarm of the bank draws have '
        'any figure firing (each bank draw ranked against the others).',
    'groups': 'A valley figure and a shape figure both fire, and their axes agree: |cosine| >= agree between the '
        'axes in whitened space (dip:j and shape:j: the residual axis of j; scan: its direction; valley and '
        'valley_scan: the sum of the axes of the two halves).',
    'dropped': 'Computed but not in the rule, because on the tuning surrogates they saw nothing that a kept figure '
        'did not: kmeans (the spread k-means takes out), a two-component mixture fit of the residual, the dip of '
        'the residual, k-means on normal scores; marginal skewness and kurtosis against a Gaussian (false alarm '
        'on every unplanted surrogate).',
    'figures disagree': 'Two or more figures fire, and not as "groups": shape figures without a valley, a '
        'valley without a shape figure, or axes that do not agree.',
    'seen by one figure only': 'Exactly one figure fires.',
    'nothing seen': 'No figure fires.',
    'scopes': 'The same rule for each dimension (its two figures) and for the dimensions together (scan, '
        'valley, valley_scan); the whole reading uses all eleven figures.',
    'anchor': 'With a group mask: per dimension, the difference of the means of marked and unmarked units in '
        'SD, against rotations of the mask inside each document (rotations draws; two-sided). A dimension '
        'stands apart when p <= anchor_alpha. Along the whitened axis from unmarked to marked: anchor shape '
        '(Jarque-Bera in normal-score space) and anchor valley (dip), each against the same figure along a '
        'random axis in the bank, p <= anchor_alpha. Reading: "apart, with a valley", "apart, shape beyond '
        'one cloud", "apart", "not apart".',
    'seen': 'In the power table a region is seen when a reading other than "nothing seen" comes in at least '
        'seen_share of the seeds; "groups" when that reading does.'}

GRID = {
    'cases': ['one: general_particular', 'one: attribution_frame', 'one: prescriptive_descriptive',
              'one: hedged_asserted', 'two: along', 'two: against', 'four: main axis'],
    'shares': [0.01, 0.02, 0.05, 0.1, 0.3, 0.5],
    'distances': [0.4, 0.7, 1.0, 1.4, 1.8, 2.5, 3.0, 4.0, 6.0],
    'layouts': ['random', 'clumped', 'spread'],
    # clumped and own spread only for these (time; see the record)
    'layout_cases': ['one: general_particular', 'one: prescriptive_descriptive', 'two: against', 'four: main axis']}
TWO = ('attribution_frame', 'hedged_asserted')  # the most correlated pair (largest difference of along/against)
CLOUDS = ('common skewed factor', 'heavier tails', 'document spread', 'no correlation', 'stronger correlation')


# --- small tools ------------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _ppf(n: int) -> np.ndarray:
    q = NormalDist().inv_cdf
    return np.array([q((i + 0.5) / n) for i in range(n)])


_GRID = np.linspace(-8, 8, 16001)
_CDF = np.array([NormalDist().cdf(v) for v in _GRID])


def cdf(z):
    return np.interp(z, _GRID, _CDF)


def normal_scores(x) -> np.ndarray:
    """Column-wise van der Waerden scores; ties get the score of their mean rank."""
    t, at = _ppf(len(x)), np.arange(len(x))
    return np.column_stack([np.interp(es.ranks(c) - 1, at, t) for c in np.asarray(x).T])


def centre(x, group) -> np.ndarray:
    group = np.asarray(group)
    size = np.maximum(np.bincount(group), 1)
    x = np.asarray(x, float)
    return x - np.column_stack([np.bincount(group, c, len(size)) / size for c in x.reshape(len(x), -1).T]
                               ).reshape(-1, *x.shape[1:])[group]


def layout(sizes) -> tuple[np.ndarray, np.ndarray]:
    """Document number and position in the document of every unit."""
    sizes = np.asarray(sizes)
    doc = np.repeat(np.arange(len(sizes)), sizes)
    return doc, np.arange(len(doc)) - (np.cumsum(sizes) - sizes)[doc]


def rank(value: float, null) -> float:
    return float((1 + (np.asarray(null) >= value).sum()) / (1 + len(null)))


def joint_distance(correlation, move) -> float:
    """Mahalanobis length of a move given in SD per dimension."""
    move = np.asarray(move, float)
    return float(np.sqrt(move @ np.linalg.solve(np.asarray(correlation), move)))


def sha(path) -> str | None:
    return ec.sha256(path) if path and Path(path).exists() else None


def _key(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def code_hashes() -> dict:
    return {n: ec.sha256(HERE / n) for n in ('epistemic_structure2.py', 'epistemic_structure.py',
                                             'epistemic_stats.py', 'epistemic_corpus.py')}


# --- what the surrogates keep -------------------------------------------------------------------

def lag_matrix(v, doc, lag: int) -> np.ndarray:
    at = np.flatnonzero(doc[:-lag] == doc[lag:])
    c = v[at].T @ v[at + lag] / len(at)
    return (c + c.T) / 2


def measure(v, doc) -> np.ndarray:
    """Correlation (first) and symmetrised cross-correlations at ``LAGS`` inside documents."""
    v = st.standardise(np.asarray(v, float))
    return np.stack([v.T @ v / len(v)] + [lag_matrix(v, doc, k) for k in LAGS])


def _psd(m) -> np.ndarray:
    w, q = np.linalg.eigh((m + m.T) / 2)
    return (q * np.maximum(w, 0)) @ q.T


def process(target, steps: int = 3000) -> np.ndarray:
    """Positive semidefinite S_c with sum_c phi_c^k S_c close to the lag-k matrices (lag 0 weighted 4)."""
    A = np.array([[p ** k if k else 1.0 for p in PHI] for k in (0, *LAGS)])
    weight = np.array([4.0] + [1.0] * len(LAGS))
    G, b = A.T * weight @ A, np.einsum('kc,k,kij->cij', A, weight, target)
    rate, S = 1 / np.linalg.eigvalsh(G)[-1], np.stack([target[0] / len(PHI)] * len(PHI))
    for _ in range(steps):
        S = np.stack([_psd(s) for s in S - rate * (np.einsum('cd,dij->cij', G, S) - b)])
    return S


def marginal(x) -> list[float]:
    """Smooth quantile function: polynomial in the normal score (degree 5, else 3, else 1), increasing."""
    q, z = np.linspace(-3, 3, 61), np.linspace(-4.2, 4.2, 400)
    y = np.quantile(x, cdf(q))
    for degree in (5, 3, 1):
        c = np.polynomial.polynomial.polyfit(q, y, degree, w=np.exp(-q * q / 8))
        if (np.diff(np.polynomial.polynomial.polyval(z, c)) > 0).all():
            return c.tolist()
    raise ValueError('no increasing marginal')


def latent(S, sizes, rng) -> np.ndarray:
    """Sum of vector AR(1) processes, restarted in every document, unit variance per part."""
    doc, pos = layout(sizes)
    total = np.zeros((len(doc), S.shape[1]))
    for phi, s in zip(PHI, S):
        w, q = np.linalg.eigh(s)
        y = rng.normal(size=(len(doc), len(s))) @ (q * np.sqrt(np.maximum(w, 0))).T
        if phi:
            y[pos > 0] *= np.sqrt(1 - phi * phi)
            step = 1
            while phi ** step > 1e-4 and step < len(doc):  # y_t = sum_s phi^s e_(t-s), by doubling
                y[step:] += y[:-step] * phi ** step * (pos[step:] >= step)[:, None]
                step *= 2
        total += y
    return total


def surrogate(props, rng, shape: str = 'matched') -> np.ndarray:
    """One unplanted surrogate: n x 5 (four scores, log length), centred on documents, standardised.

    ``shape``: ``matched`` the smooth marginals of the properties; ``gaussian``; ``uniform``."""
    doc, _ = layout(props['doc_sizes'])
    S = np.asarray(props['process'])
    y = latent(S, props['doc_sizes'], rng) / np.sqrt(S.sum(0).diagonal())
    if shape == 'matched':
        y = np.column_stack([np.polynomial.polynomial.polyval(np.clip(c, -4.2, 4.2), m)
                             for c, m in zip(y.T, props['marginals'])])
    elif shape == 'uniform':
        y = cdf(y)
    return st.standardise(centre(y, doc))


def fit_properties(v, doc, P=PARAMS) -> dict:
    """Surrogate properties of the columns of ``v`` (scores, then log length), centred on documents.

    The process is corrected until surrogates (after their own centring) have the measured matrices."""
    rng = np.random.default_rng([P['seed'], FAMILY['fit']])
    v = st.standardise(centre(v, doc))
    want = measure(v, doc)
    props = {'doc_sizes': np.bincount(doc).tolist(), 'marginals': [marginal(c) for c in v.T]}
    target = want.copy()
    for _ in range(6):
        props['process'] = process(target).tolist()
        got = np.mean([measure(surrogate(props, rng), doc) for _ in range(P['fit_draws'])], axis=0)
        target += 0.8 * (want - got)
    q = (0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98)
    fake = np.mean([np.quantile(surrogate(props, rng), q, axis=0) for _ in range(P['fit_draws'])], axis=0)
    props |= {'lags': list(LAGS), 'measured': want.tolist(), 'achieved': got.tolist(),
              'quantile_error': float(np.abs(fake - np.quantile(v, q, axis=0)).max()),
              'correlation_error': float(np.abs(got[0] - want[0]).max()),
              'autocorrelation_error': float(np.abs(got[1:] - want[1:]).max())}
    props['within_bounds'] = all(props[f'{k}_error'] < b for k, b in BOUNDS.items())
    return props


def correlation(props) -> np.ndarray:
    return np.asarray(props['measured'])[0][:M, :M]


# --- groups ---------------------------------------------------------------------------------------

def move_of(case: str, props) -> np.ndarray:
    kind, what = case.split(': ', 1)
    if kind == 'one':
        return np.eye(M)[DIMS.index(what)]
    if kind == 'two':
        a, b = (DIMS.index(d) for d in TWO)
        out = np.zeros(M)
        out[a], out[b] = 1, (1 if what == 'along' else -1) * np.sign(correlation(props)[a, b])
        return out
    v = np.linalg.eigh(correlation(props))[1][:, -1]  # main axis
    return np.sign(v if v.sum() >= 0 else -v)


def group_rows(doc, share: float, kind: str, rng) -> np.ndarray:
    """``random``: anywhere; ``clumped``: passages of 10 units in documents that hold the group at about
    60 % density."""
    n, count = len(doc), round(share * len(doc))
    group = np.zeros(n, bool)
    if kind != 'clumped':
        group[rng.choice(n, count, replace=False)] = True
        return group
    size, chosen, held = np.bincount(doc), [], 0
    for d in rng.permutation(len(size)):
        if held >= min(count / 0.6, n):
            break
        chosen.append(d)
        held += size[d]
    pos = np.arange(n) - (np.cumsum(size) - size)[doc]
    block = doc * 100000 + pos // 10
    blocks = rng.permutation(np.unique(block[np.isin(doc, chosen)]))
    rank_of = {b: i for i, b in enumerate(blocks)}
    key = np.array([rank_of.get(b, len(blocks)) for b in block])
    order = np.lexsort((pos, key))
    group[order[:count]] = True
    return group


def plant(x, doc, move, share: float, distance: float, kind: str, rng, spread: float = PARAMS['spread']):
    """Move a group by ``distance`` SD (of the scores before planting) along ``move``; ``kind``: random,
    clumped, or spread (random members whose own spread is ``spread`` times the rest's). The result is
    centred on documents again and standardised, as part 2b's scores are."""
    group = group_rows(doc, share, 'clumped' if kind == 'clumped' else 'random', rng)
    y = np.array(x, float)
    if kind == 'spread':
        y[group] *= spread
    y[group] += distance * np.asarray(move, float)
    return st.standardise(centre(y, doc)), group


def marks(group, rng, recall: float = PARAMS['recall'], wrong: float = PARAMS['wrong']) -> np.ndarray:
    """A mask with ``recall`` of the group and a share ``wrong`` of members from outside it."""
    inside, outside = np.flatnonzero(group), np.flatnonzero(~group)
    take = round(recall * len(inside))
    extra = round(take * wrong / (1 - wrong))
    mask = np.zeros(len(group), bool)
    mask[rng.choice(inside, take, replace=False)] = True
    mask[rng.choice(outside, min(extra, len(outside)), replace=False)] = True
    return mask


def cloud(name: str, props, rng) -> np.ndarray:
    """Scores without groups that break the surrogate model (four columns)."""
    doc, _ = layout(props['doc_sizes'])
    if name in ('no correlation', 'stronger correlation'):
        S = np.asarray(props['process'])
        k = 0.0 if name == 'no correlation' else 1.8
        S = np.stack([_psd(np.diag(np.diag(s)) + k * (s - np.diag(np.diag(s)))) for s in S])
        return surrogate(dict(props, process=S.tolist()), rng)[:, :M]
    x = surrogate(props, rng)[:, :M]
    if name == 'common skewed factor':
        x = x + 0.8 * (rng.exponential(size=len(x)) - 1)[:, None] * np.array([1, 1, 0, 1])
    elif name == 'heavier tails':
        x = x / np.sqrt(rng.chisquare(8, len(x)) / 8)[:, None]
    elif name == 'document spread':
        x = x * np.exp(rng.normal(0, 0.2, len(props['doc_sizes'])))[doc][:, None]
    return st.standardise(centre(x, doc))


# --- figures --------------------------------------------------------------------------------------

_PAIRS = list(combinations_with_replacement(range(M), 2))
_I, _J = (np.array(v) for v in zip(*_PAIRS))
_MULT = np.array([1.0 if a == b else 2.0 for a, b in _PAIRS])


def moments(z) -> tuple[np.ndarray, np.ndarray]:
    q = z[:, _I] * z[:, _J]
    return q.T @ z / len(z), q.T @ q / len(z)


def jarque_bera(axes, mom, n: int) -> np.ndarray:
    """n (skew^2 / 6 + excess kurtosis^2 / 24) of unit-variance projections, from third and fourth moments."""
    axes = np.atleast_2d(axes)
    p = axes[:, _I] * axes[:, _J] * _MULT
    return n * (((p @ mom[0]) * axes).sum(1) ** 2 / 6 + ((p @ mom[1] * p).sum(1) - 3) ** 2 / 24)


@lru_cache(maxsize=2)
def sphere(k: int) -> np.ndarray:
    v = np.random.default_rng(0).normal(size=(k, M))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def whiten(g) -> tuple[np.ndarray, np.ndarray]:
    w, q = np.linalg.eigh(g.T @ g / len(g))
    W = (q / np.sqrt(w)) @ q.T
    return g @ W, W


def dip(y, thin: int) -> float:
    """Hartigan's dip on every ``thin``-th order statistic (error at most about thin / 2n)."""
    return st.dip(np.sort(y)[thin // 2::thin])


def choices(doc, seed: int, P) -> dict:
    """The random parts of one reading: the k-means subsample, the half of the documents, the random axis."""
    rng = np.random.default_rng([P['seed'], 10, seed])
    n = len(doc)
    docs = rng.permutation(int(doc.max()) + 1)
    return {'subsample': np.sort(rng.choice(n, min(P['subsample'], n), replace=False)),
            'half': np.isin(doc, docs[:len(docs) // 2]), 'axis': _unit(rng.normal(size=M))}


def _unit(v):
    return v / np.linalg.norm(v)


def _kaxis(z, seed, P) -> tuple[np.ndarray, float]:
    c, w = st.kmeans(z, 2, seed, P['restarts'], P['max_iter'])
    return _unit(c[1] - c[0]), 1 - w / ((z - z.mean(0)) ** 2).sum()


def figures(x, doc, seed: int, P, mask=None, tune: bool = False) -> tuple[dict, dict]:
    """(values, axes) of the rule's figures for scores ``x`` (n x 4); with ``mask`` the anchor too.

    Bank draws (``mask`` is None) carry the anchor figures along their random axis."""
    x = st.standardise(np.asarray(x, float)[:, :M])
    n, pick = len(x), choices(doc, seed, P)
    Z, W = whiten(normal_scores(x))
    R, V = whiten(x)
    mom, out, ax = moments(Z), {}, {}
    for j in range(M):
        a = _unit(W[:, j])
        out[f'dip:{j}'], out[f'shape:{j}'] = dip(x[:, j], P['thin']), float(jarque_bera(a, mom, n)[0])
        ax[f'dip:{j}'] = ax[f'shape:{j}'] = a
        if tune:
            from_mix = mixture(Z @ a)
            out[f'mixture:{j}'], out[f'marginal:{j}'] = from_mix, float(
                n * ((x[:, j] ** 3).mean() ** 2 / 6 + ((x[:, j] ** 4).mean() - 3) ** 2 / 24))
            out[f'dip_residual:{j}'] = dip(R @ _unit(V[:, j]), P['thin'])
    D = sphere(P['directions'])
    s = jarque_bera(D, mom, n)
    out['scan'], ax['scan'] = float(s.max()), D[s.argmax()]
    ax['kmeans'], out['kmeans'] = _kaxis(R[pick['subsample']], seed, P)
    half, sub = pick['half'], np.zeros(n, bool)
    sub[pick['subsample']] = True
    v, axis = [], np.zeros(M)
    for h in (half, ~half):
        a, _ = _kaxis(R[sub & h], seed, P)
        v.append(dip(R[~h] @ a, max(P['thin'] // 2, 1)) * np.sqrt((~h).sum()))
        axis += a * (np.sign(a @ ax['kmeans']) or 1)
    out['valley'], ax['valley'] = float(np.mean(v)), _unit(axis)
    vs, axis = [], np.zeros(M)
    for h in (half, ~half):
        a = D[jarque_bera(D, moments(Z[h]), 1).argmax()]
        vs.append(dip(R[~h] @ a, max(P['thin'] // 2, 1)) * np.sqrt((~h).sum()))
        axis += a * (np.sign(a @ ax['scan']) or 1)
    out['valley_scan'], ax['valley_scan'] = float(np.mean(vs)), _unit(axis)
    if tune:
        out['kmeans_normal'] = _kaxis(Z[pick['subsample']], seed, P)[1]
    if mask is None:
        u = pick['axis']
        out['axis_shape'], out['axis_dip'] = float(jarque_bera(u, mom, n)[0]), dip(R @ u, P['thin'])
    else:
        out |= _mask_axis(Z, R, mom, mask, P)
    return out, ax


def _mask_axis(Z, R, mom, mask, P) -> dict:
    """Anchor shape and valley along the whitened axis from unmarked to marked units."""
    mask = np.asarray(mask, bool)
    a = _unit(Z[mask].mean(0) - Z[~mask].mean(0))
    b = _unit(R[mask].mean(0) - R[~mask].mean(0))
    return {'axis_shape': float(jarque_bera(a, mom, len(Z))[0]), 'axis_dip': dip(R @ b, P['thin'])}


def null_anchor(x, doc, seed: int, P, rng) -> dict:
    """Anchor figures for masks drawn without any group (``random`` and ``clumped`` rows, share 0.1 with
    the stated recall and wrong members): p of the shift per dimension and the axis figures, unranked."""
    x = st.standardise(np.asarray(x, float)[:, :M])
    Z, R = whiten(normal_scores(x))[0], whiten(x)[0]
    mom, out = moments(Z), {}
    for kind in ('random', 'clumped'):
        mask = marks(group_rows(doc, 0.1, kind, rng), rng, P['recall'], P['wrong'])
        out[kind] = {'p_shift': shift(x, doc, mask, seed, P)[1].tolist()} | _mask_axis(Z, R, mom, mask, P)
    return out


_EDGE = np.linspace(-6, 6, 241)
_MID = (_EDGE[1:] + _EDGE[:-1]) / 2


def mixture(y, iters: int = 80) -> float:
    """Likelihood ratio of the best two-component normal mixture (binned EM, five starts) over one normal."""
    h = np.histogram(np.clip(y, -5.99, 5.99), _EDGE)[0].astype(float)
    n, best = h.sum(), -np.inf
    for w, m, s in (((.5, .5), (-.8, .8), (.6, .6)), ((.9, .1), (-.17, 1.5), (.9, .7)),
                    ((.1, .9), (-1.5, .17), (.7, .9)), ((.98, .02), (-.05, 2.5), (.95, .5)),
                    ((.02, .98), (-2.5, .05), (.5, .95))):
        w, m, s = map(np.array, (w, m, s))
        for _ in range(iters):
            d = w * np.exp(-(_MID[:, None] - m) ** 2 / (2 * s * s)) / (s * 2.5066282746)
            t = d.sum(1) + 1e-300
            r = d / t[:, None] * h[:, None]
            k = r.sum(0) + 1e-9
            w, m = k / n, (r * _MID[:, None]).sum(0) / k
            s = np.sqrt(np.maximum((r * (_MID[:, None] - m) ** 2).sum(0) / k, 0.04))
        best = max(best, h @ np.log(t))
    mu = h @ _MID / n
    sd = np.sqrt(h @ (_MID - mu) ** 2 / n)
    return float(2 * (best - h @ (-(_MID - mu) ** 2 / (2 * sd * sd) - np.log(sd * 2.5066282746))))


def shift(x, doc, mask, seed: int, P) -> tuple[np.ndarray, np.ndarray]:
    """Difference of means marked minus unmarked per column (SD units), and two-sided p against rotations
    of the mask inside each document."""
    x, mask = st.standardise(np.asarray(x, float)[:, :M]), np.asarray(mask, bool)
    m = mask.sum()
    if m == 0 or m == len(mask):
        return np.zeros(M), np.ones(M)
    size = np.bincount(doc)
    start, pos = np.cumsum(size) - size, np.arange(len(doc)) - (np.cumsum(size) - size)[doc]
    rows = np.flatnonzero(mask)
    rng = np.random.default_rng([P['seed'], 11, seed])
    total = x.sum(0)

    def gap(s):
        return s / m - (total - s) / (len(x) - m)
    real = gap(x[rows].sum(0))
    null = np.empty((P['rotations'], M))
    for r in range(P['rotations']):
        offset = rng.integers(0, size)
        null[r] = gap(x[start[doc[rows]] + (pos[rows] + offset[doc[rows]]) % size[doc[rows]]].sum(0))
    p = np.array([rank(abs(real[j]), np.abs(null[:, j])) for j in range(M)])
    return real, p


# --- bank, rule, reading ----------------------------------------------------------------------------

def bank_draw(props, P, index: int, family: str = 'bank', shape: str = 'matched') -> dict:
    rng = np.random.default_rng([P['seed'], FAMILY[family], index])
    x = surrogate(props, rng, shape)[:, :M]
    return figures(x, layout(props['doc_sizes'])[0], 100000 * FAMILY[family] + index, P)[0]


def make_bank(props, P) -> dict:
    """In-process bank of ``bank_draws`` draws: {figure: values}."""
    rows = [bank_draw(props, P, i) for i in range(P['bank_draws'])]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def calibrate(bank) -> dict:
    """The common alpha of ``RULE_TEXT['alpha']`` and the per-figure rate at it, on the bank itself."""
    names = RULE['figures']
    B = len(bank[names[0]])
    ps = np.column_stack([(1 + (bank[f][None, :] >= bank[f][:, None]).sum(1) - 1) / B for f in names])
    low = ps.min(1)
    candidates = np.unique(ps)
    ok = [a for a in candidates if (low <= a).mean() <= RULE['whole_alarm']]
    alpha = float(max(ok)) if ok else float(1 / (B + 1))
    return {'alpha': alpha, 'bank_draws': B, 'bank_alarm': float((low <= alpha).mean()),
            'per_figure': {f: float((ps[:, i] <= alpha).mean()) for i, f in enumerate(names)}}


def _agree(a, b) -> bool:
    return abs(float(np.dot(a, b))) >= RULE['agree']


def _verdict(fired, axes) -> str:
    if not fired:
        return NOTHING
    if len(fired) == 1:
        return ONE
    if any(_agree(axes[v], axes[s]) for v in fired if v in VALLEYS for s in fired if s not in VALLEYS):
        return GROUPS
    return DISAGREE


def reading(p: dict, axes: dict, alpha: float) -> dict:
    fired = [f for f in RULE['figures'] if p[f] <= alpha]
    return {'whole': _verdict(fired, axes), 'fired': fired,
            'scopes': {s: _verdict([f for f in fired if f in names], axes) for s, names in SCOPES.items()}}


def anchor_reading(p_shift, p_shape, p_dip) -> dict:
    a = RULE['anchor_alpha']
    apart = [DIMS[j] for j in range(M) if p_shift[j] <= a]
    out = (NOT_APART if not apart else APART_VALLEY if p_dip <= a else APART_SHAPE if p_shape <= a else APART)
    return {'reading': out, 'apart': apart}


def assess(x, doc, seed: int, bank, rule, P, mask=None) -> dict:
    """The rule (and, with a mask, the anchor) on one score set."""
    values, axes = figures(x, doc, seed, P, mask)
    p = {f: rank(values[f], bank[f]) for f in RULE['figures']}
    out = reading(p, axes, rule['alpha']) | {'p': p}
    if mask is not None:
        d, ps = shift(x, doc, mask, seed, P)
        out['anchor'] = anchor_reading(ps, rank(values['axis_shape'], bank['axis_shape']),
                                       rank(values['axis_dip'], bank['axis_dip']))
        out['anchor'] |= {'difference': d.tolist(), 'p_shift': ps.tolist(),
                          'p_shape': rank(values['axis_shape'], bank['axis_shape']),
                          'p_dip': rank(values['axis_dip'], bank['axis_dip'])}
    return out


def falls(distances, rates, seeds) -> list[int]:
    """Indices where a rate is lower than an earlier (shorter) distance's by more than two standard errors."""
    out = []
    for i in range(1, len(rates)):
        k = int(np.argmax(rates[:i]))
        se = np.sqrt(rates[k] * (1 - rates[k]) / seeds[k] + rates[i] * (1 - rates[i]) / seeds[i])
        if rates[k] - rates[i] > max(2 * se, 1e-9) and rates[k] - rates[i] > 0.1:
            out.append(i)
    return out


def drops(rates) -> dict:
    """Every distance whose rate lies below the highest rate at a shorter distance: all of them, and those
    0.1 or more below it."""
    gaps = [max(rates[:i]) - rates[i] for i in range(1, len(rates))]
    return {'all': sum(g > 1e-9 for g in gaps), 'at_least_0.1': sum(g >= 0.1 - 1e-9 for g in gaps)}


# --- spaces for part 2b ---------------------------------------------------------------------------------

def without_length(x, length, doc) -> np.ndarray:
    """Scores with log length (and one constant per document) regressed out, column by column."""
    return np.column_stack([es.residual(c, np.asarray(length, float)[:, None], doc) for c in np.asarray(x).T])


def autocorrelations(x, doc) -> dict:
    return {str(k): st.autocorrelation(np.asarray(x), doc, k) for k in (1, 2, 5, 20)}


def without_sections(x, doc, section, least: int = PARAMS['section_least']):
    """Centred on sections of at least ``least`` units, on the document otherwise; autocorrelation before
    (document-centred) and after."""
    x = np.asarray(x, float)
    big = np.bincount(section)[section] >= least
    by_doc = centre(x, doc)
    out = np.where(big[:, None], centre(x, section), by_doc)
    return out, autocorrelations(by_doc, doc), autocorrelations(out, doc)


def sections(frame, ids) -> np.ndarray:
    """Section number per unit: runs of one heading inside one document of the frame (streamed)."""
    want, code, last, n = {s: i for i, s in enumerate(ids)}, np.full(len(ids), -1), None, -1
    for row in ec.read_jsonl(frame):
        key = (row['doc_id'], row['context']['heading'])
        if key != last:
            n, last = n + 1, key
        at = want.get(row['sentence_id'])
        if at is not None:
            code[at] = n
    if (code < 0).any():
        raise SystemExit('refused: units that the frame does not hold')
    return np.unique(code, return_inverse=True)[1]


# --- files ------------------------------------------------------------------------------------------------

def load_units(path) -> dict:
    """Document, first member and word count per unit; exact duplicate texts are dropped (first kept),
    as in run ep17. Texts are not kept."""
    seen, doc, first, words, keep = set(), [], [], [], []
    for u in ec.read_jsonl(path):
        key = hashlib.sha256(' '.join(u['text'].split()).encode()).digest()[:16]
        keep.append(key not in seen)
        seen.add(key)
        if keep[-1]:
            doc.append(u['doc'])
            first.append(u['members'][0])
            words.append(len(u['text'].split()))
    return {'doc': np.array(doc), 'first': first, 'words': np.array(words), 'keep': np.array(keep)}


def project(vectors, directions, keep, block: int) -> tuple[np.ndarray, int]:
    store = np.load(vectors, mmap_mode='r')
    if len(store) != len(keep):
        raise SystemExit('refused: vectors and units differ in number')
    D, out, peak = np.asarray(directions, float).T, [], 0
    for i in range(0, len(store), block):
        part = np.asarray(store[i:i + block], float)
        peak = max(peak, len(part))
        out.append(part[keep[i:i + block]] @ D)
    return np.concatenate(out), peak


def scores(args, P) -> tuple[np.ndarray, dict, dict]:
    """Scores in the chosen space, units, and what the space removal did (numbers only)."""
    units = load_units(args['units'])
    directions = np.load(args['directions'])
    if directions.shape[0] != M:
        raise SystemExit(f'refused: {M} directions expected')
    x, peak = project(args['vectors'], directions, units['keep'], P['block'])
    doc, length, info = units['doc'], np.log(np.maximum(units['words'], 1)), {'peak_vectors': peak}
    space = args.get('space', 'document')
    if space == 'length':
        x = without_length(x, length, doc)
    elif space == 'section':
        if not args.get('frame'):
            raise SystemExit('refused: the section space needs --frame')
        section = sections(args['frame'], units['first'])
        x, before, after = without_sections(x, doc, section, P['section_least'])
        info |= {'sections': int(section.max() + 1), 'autocorrelation_before': before, 'autocorrelation_after': after,
                 'units_in_small_sections': int((np.bincount(section)[section] < P['section_least']).sum())}
    else:
        x = centre(x, doc)
    return np.column_stack([x, length]), units, info


def _inputs(args) -> dict:
    return {k: sha(args.get(k)) for k in ('units', 'vectors', 'directions', 'mask', 'frame')}


def _out(args) -> Path:
    out = Path(args['out'])
    out.mkdir(parents=True, exist_ok=True)
    return out


def _dump(path, record, rounded: bool = True):
    """Write a record; figures that later decide (alpha, bank values) are written unrounded."""
    record = st._rounded(record) if rounded else record
    Path(path).write_text(json.dumps(record, indent=1, allow_nan=False), encoding='utf-8')
    return record


def properties(args, P=PARAMS) -> dict:
    began = time.perf_counter()
    v, units, info = scores(args, P)
    props = fit_properties(v, units['doc'], P)
    props |= {'space': args.get('space', 'document'), 'inputs': _inputs(args), 'units': len(v),
              'names': [*DIMS, 'log_length'], 'removal': info, 'peak_vectors': info['peak_vectors'],
              'seconds': time.perf_counter() - began}
    Path(_out(args) / 'properties.json').write_text(json.dumps(props, indent=1), encoding='utf-8')
    return props


def _load(args, name):
    path = Path(args['out']) / name
    if not path.exists():
        raise SystemExit(f'refused: {name} is missing')
    return json.loads(path.read_text(encoding='utf-8'))


def _spread(tasks, work, path: Path, header: dict, workers: int) -> list:
    """Run ``work`` over ``tasks`` in ``workers`` processes (this one included), appending JSON lines to
    ``path``.<i>; finished tasks (by ``key``) are skipped, a header that differs is refused."""
    done = {}
    for part in sorted(path.parent.glob(path.name + '.*')):
        lines = part.read_text(encoding='utf-8').splitlines()
        if not lines:
            continue
        if json.loads(lines[0]) != header:
            raise SystemExit(f'refused: {part.name} was made with other settings')
        for line in lines[1:]:
            row = json.loads(line)
            done[row['key']] = row
    todo = [t for t in tasks if t['key'] not in done]

    def go(mine, i):
        file = path.parent / f'{path.name}.{i}'
        new = not file.exists() or not file.read_text(encoding='utf-8')
        with file.open('a', encoding='utf-8') as fh:
            if new:
                fh.write(json.dumps(header) + '\n')
            for t in mine:
                fh.write(json.dumps(work(t), allow_nan=False) + '\n')
                fh.flush()
    if todo:
        procs = [multiprocessing.get_context('fork').Process(target=go, args=(todo[i::workers], i))
                 for i in range(1, workers)]
        for p in procs:
            p.start()
        go(todo[0::workers], 0)
        for p in procs:
            p.join()
            if p.exitcode:
                raise SystemExit(f'worker failed with {p.exitcode}')
        return _spread(tasks, work, path, header, 1)
    return [done[t['key']] for t in tasks]


def _bank_from(rows) -> dict:
    return {k: np.array([r['values'][k] for r in rows]) for k in rows[0]['values']}


def bank_command(args, P=PARAMS, workers: int = 3) -> dict:
    """Bank, alpha, false alarms on fresh surrogates and on clouds that break the model."""
    out, props = _out(args), _load(args, 'properties.json')
    header = {'properties': ec.sha256(out / 'properties.json'), 'params': P, 'code': code_hashes(), 'rule': RULE}
    tasks = ([{'key': f'bank {i}', 'kind': 'bank', 'i': i} for i in range(P['bank_draws'])]
             + [{'key': f'check {i}', 'kind': 'check', 'i': i} for i in range(P['check_draws'])]
             + [{'key': f'{c} {i}', 'kind': c, 'i': i} for c in CLOUDS for i in range(P['cloud_draws'])])

    def work(t):
        if t['kind'] == 'bank':
            return {'key': t['key'], 'values': bank_draw(props, P, t['i'], t['kind'])}
        if t['kind'] == 'check':
            rng = np.random.default_rng([P['seed'], FAMILY['check'], t['i']])
            x = surrogate(props, rng)[:, :M]
            doc = layout(props['doc_sizes'])[0]
            return {'key': t['key'], 'values': figures(x, doc, 100000 * FAMILY['check'] + t['i'], P)[0],
                    'null_anchor': null_anchor(x, doc, 100000 * FAMILY['check'] + t['i'], P, rng)}
        rng = np.random.default_rng([P['seed'], FAMILY['clouds'], CLOUDS.index(t['kind']), t['i']])
        x = cloud(t['kind'], props, rng)
        return {'key': t['key'], 'values': figures(x, layout(props['doc_sizes'])[0], 600000 + t['i'], P)[0]}
    rows = _spread(tasks, work, out / 'draws.jsonl', header, workers)
    bank_rows = [r for r in rows if r['key'].startswith('bank ')]
    with (out / 'bank.jsonl').open('w', encoding='utf-8') as fh:
        fh.write(json.dumps(header) + '\n')
        for r in bank_rows:
            fh.write(json.dumps(r) + '\n')
    bank = _bank_from(bank_rows)
    rule = calibrate(bank)
    doc, _ = layout(props['doc_sizes'])

    def rates(kind):
        got = [r for r in rows if r['key'].rsplit(' ', 1)[0] == kind]
        if not got:
            return None
        reads = [reading({f: rank(r['values'][f], bank[f]) for f in RULE['figures']}, _dummy_axes(), rule['alpha'])
                 for r in got]
        fired = {f: float(np.mean([f in g['fired'] for g in reads])) for f in RULE['figures']}
        return {'draws': len(got), 'any': float(np.mean([g['whole'] != NOTHING for g in reads])),
                'per_figure': fired, 'anchor_shape': float(np.mean([rank(r['values']['axis_shape'], bank['axis_shape'])
                                                                    <= RULE['anchor_alpha'] for r in got])),
                'anchor_dip': float(np.mean([rank(r['values']['axis_dip'], bank['axis_dip']) <= RULE['anchor_alpha']
                                             for r in got])),
                'two_or_more': float(np.mean([len(g['fired']) >= 2 for g in reads])),
                'valley_and_shape': float(np.mean([any(f in VALLEYS for f in g['fired'])
                                                   and any(f not in VALLEYS for f in g['fired']) for g in reads]))}
    got = [r for r in rows if r['key'].startswith('check ')]

    def null_rate(kind):
        return float(np.mean([anchor_reading(r['null_anchor'][kind]['p_shift'],
                                             rank(r['null_anchor'][kind]['axis_shape'], bank['axis_shape']),
                                             rank(r['null_anchor'][kind]['axis_dip'], bank['axis_dip']))['reading']
                              != NOT_APART for r in got]))
    check = rates('check')
    if check is not None:
        check['null_mask_anchor'] = {k: null_rate(k) for k in ('random', 'clumped')}
    record = rule | {'bank_sha256': ec.sha256(out / 'bank.jsonl'), 'properties_sha256': header['properties'],
                     'check': check, 'code': header['code'], 'clouds': {c: rates(c) for c in CLOUDS}, 'params': P,
                     'note': 'check and clouds: "groups" needs agreeing axes, which bank rows do not store; '
                             'valley_and_shape is its upper bound there.'}
    return _dump(out / 'calibration.json', record, rounded=False)


def _dummy_axes():
    return {f: np.eye(M)[0] for f in RULE['figures']}


def power_cell(props, bank, rule, P, t) -> dict:
    """One planted data set: reading, scopes and anchor."""
    rng = np.random.default_rng([P['seed'], FAMILY['power'], t['index']])
    doc, _ = layout(props['doc_sizes'])
    x = surrogate(props, rng)[:, :M]
    move = move_of(t['case'], props)
    y, group = plant(x, doc, move, t['share'], t['distance'], t['layout'], rng, P['spread'])
    got = assess(y, doc, 500000 + t['index'], bank, rule, P, marks(group, rng, P['recall'], P['wrong']))
    moved = [DIMS[j] for j in range(M) if move[j]]
    return {'key': t['key'], 'whole': got['whole'], 'fired': got['fired'],
            'scopes': {s: got['scopes'][s] for s in [*moved, 'joint']},
            'anchor': got['anchor']['reading'], 'apart_moved': all(d in got['anchor']['apart'] for d in moved)}


def _cells(grid) -> list[tuple]:
    out = []
    for case in grid['cases']:
        for kind in grid['layouts']:
            if kind != 'random' and case not in grid.get('layout_cases', grid['cases']):
                continue
            out += [(case, kind, s, d) for s in grid['shares'] for d in grid['distances']]
    return out


def _task(cell, seed):
    case, kind, share, distance = cell
    index = int(_key([case, kind, share, distance])[:7], 16) * 1000 + seed
    return {'key': f'{case}|{kind}|{share}|{distance}|{seed}', 'case': case, 'layout': kind, 'share': share,
            'distance': distance, 'seed': seed, 'index': index}


def _summary(cell, rows, props) -> dict:
    case, kind, share, distance = cell
    move = move_of(case, props)
    n = len(rows)
    rate = {r: sum(x['whole'] == r for x in rows) / n for r in READINGS}
    return {'case': case, 'layout': kind, 'share': share, 'distance': distance, 'seeds': n,
            'joint_distance': distance * joint_distance(correlation(props), move), 'whole': rate,
            'seen': 1 - rate[NOTHING],
            'scope_groups': float(np.mean([any(v == GROUPS for k, v in x['scopes'].items() if k != 'joint')
                                           for x in rows])),
            'anchor': {r: sum(x['anchor'] == r for x in rows) / n for r in ANCHOR_READINGS},
            'apart': float(np.mean([x['apart_moved'] for x in rows]))}


def power(args, P=PARAMS, grid=GRID, workers: int = 3) -> dict:
    began, out = time.perf_counter(), _out(args)
    props, calib = _load(args, 'properties.json'), _load(args, 'calibration.json')
    bank_rows = [json.loads(line) for line in (out / 'bank.jsonl').read_text(encoding='utf-8').splitlines()[1:]]
    if calib['bank_sha256'] != ec.sha256(out / 'bank.jsonl') or calib['params'] != P:
        raise SystemExit('refused: the bank, its calibration or the parameters do not belong together')
    if calib.get('code') != code_hashes():
        raise SystemExit('refused: the calibration was made with other code')
    bank = _bank_from(bank_rows)
    header = {'calibration': ec.sha256(out / 'calibration.json'), 'params': P, 'code': code_hashes(), 'rule': RULE,
              'grid': grid}
    cells = _cells(grid)

    def work(t):
        return power_cell(props, bank, calib, P, t)
    tasks = [_task(c, s) for c in cells for s in range(P['seeds'])]
    rows = _spread(tasks, work, out / 'power-cells.jsonl', header, workers)
    by = {}
    for t, r in zip(tasks, rows):
        by.setdefault((t['case'], t['layout'], t['share'], t['distance']), []).append(r)
    summary = [_summary(c, by[c], props) for c in cells]
    flags, drop = [], {}
    for case, kind, share in dict.fromkeys((c[0], c[1], c[2]) for c in cells):
        row = [s for s in summary if (s['case'], s['layout'], s['share']) == (case, kind, share)]
        for what, get in (('seen', lambda s: s['seen']), ('groups', lambda s: s['whole'][GROUPS]),
                          ('apart', lambda s: s['apart'])):
            d = drops([get(s) for s in row])
            drop[what] = {k: drop.get(what, {}).get(k, 0) + v for k, v in d.items()}
            for i in falls([s['distance'] for s in row], [get(s) for s in row], [s['seeds'] for s in row]):
                flags.append({'case': case, 'layout': kind, 'share': share, 'distance': row[i]['distance'], 'rate': what})
    record = {'cells': summary, 'falls': flags, 'drops': drop, 'header': header, 'calibration_sha256': header['calibration'],
              'code': header['code'], 'params': P, 'grid': grid, 'datasets': len(rows),
              'smallest': smallest(summary), 'seconds': time.perf_counter() - began}
    _dump(out / 'power.json', record)
    print(table(summary), flush=True)
    return record


def smallest(summary) -> dict:
    """Per case, layout and share: the shortest distance from which the share of seeds reaches
    ``seen_share`` and stays there at every longer distance (None: never)."""
    out = {}
    for s in summary:
        out.setdefault(f"{s['case']}|{s['layout']}|{s['share']}", []).append(s)
    result = {}
    for key, row in out.items():
        row.sort(key=lambda s: s['distance'])
        result[key] = {}
        for what, get in (('seen', lambda s: s['seen']), ('groups', lambda s: s['whole'][GROUPS]),
                          ('apart', lambda s: s['apart'])):
            ok = [get(s) >= RULE['seen_share'] for s in row]
            first = next((i for i in range(len(ok)) if all(ok[i:])), None)
            result[key][what] = None if first is None else row[first]['distance']
            result[key][f'{what}_joint'] = None if first is None else row[first]['joint_distance']
    return result


def table(summary) -> str:
    """Markdown: per row, every distance as seen / groups / anchor apart, in tenths of the seeds."""
    dists = sorted({s['distance'] for s in summary})
    lines = ['| Case | Layout | Share | Seeds | ' + ' | '.join(f'{d:g}' for d in dists) + ' |',
             '| --- | --- | ---: | ---: |' + ' ---: |' * len(dists)]
    rows = {}
    for s in summary:
        rows.setdefault((s['case'], s['layout'], s['share']), {})[s['distance']] = s
    for (case, kind, share), at in rows.items():
        seeds = sorted({s['seeds'] for s in at.values()})
        lines.append(f'| {case} | {kind} | {share:g} | {"-".join(map(str, dict.fromkeys(seeds[::len(seeds) - 1 or 1])))} | ' + ' | '.join(
            f"{_t(at[d]['seen'])}/{_t(at[d]['whole'][GROUPS])}/{_t(at[d]['apart'])}" if d in at else '-'
            for d in dists) + ' |')
    return '\n'.join(lines)


def _t(v) -> str:
    return str(int(round(10 * v)))


# --- tune and refit ---------------------------------------------------------------------------------

TUNE_CASES = ['one: general_particular', 'one: prescriptive_descriptive', 'two: along', 'two: against',
              'four: main axis']


def tune(args, P=PARAMS, workers: int = 3, draws: int = 300, seeds: int = 5) -> dict:
    """Candidate detectors on the tuning seeds: false alarms against three references, clouds, power."""
    out, props = _out(args), _load(args, 'properties.json')
    doc, _ = layout(props['doc_sizes'])
    header = {'properties': ec.sha256(out / 'properties.json'), 'params': P, 'code': code_hashes(), 'tune': [draws, seeds]}
    tasks = [{'key': f'{k} {i}', 'kind': k, 'i': i} for k in ('matched', 'gaussian', 'uniform') for i in range(draws)]
    tasks += [{'key': f'{c} {i}', 'kind': c, 'i': i} for c in CLOUDS[:3] for i in range(15)]
    tasks += [{'key': f'{c}|{s}|{d}|{i}', 'kind': 'plant', 'case': c, 'share': s, 'distance': d, 'i': i}
              for c in TUNE_CASES for s in (0.02, 0.1, 0.5) for d in (1.0, 1.8, 2.5, 3.0, 4.0, 6.0) for i in range(seeds)]

    def work(t):
        rng = np.random.default_rng([P['seed'], FAMILY['tune'], int(_key(t['key'])[:8], 16)])
        if t['kind'] in ('matched', 'gaussian', 'uniform'):
            x = surrogate(props, rng, t['kind'])[:, :M]
        elif t['kind'] == 'plant':
            x = plant(surrogate(props, rng)[:, :M], doc, move_of(t['case'], props), t['share'], t['distance'],
                      'random', rng)[0]
        else:
            x = cloud(t['kind'], props, rng)
        return {'key': t['key'], 'values': figures(x, doc, int(_key(t['key'])[:6], 16), P, tune=True)[0]}
    rows = dict(zip([t['key'] for t in tasks], _spread(tasks, work, out / 'tune-draws.jsonl', header, workers)))
    names = [k for k in rows[tasks[0]['key']]['values'] if not k.startswith('axis_')]
    refs = {k: {f: np.array([rows[f'{k} {i}']['values'][f] for i in range(draws)]) for f in names}
            for k in ('matched', 'gaussian', 'uniform')}
    limit = {k: {f: np.quantile(v, 0.99) for f, v in r.items()} for k, r in refs.items()}

    def fire(keys, ref):
        return {f: float(np.mean([rows[k]['values'][f] > limit[ref][f] for k in keys])) for f in names}
    record = {'draws': draws, 'seeds': seeds, 'limit': '99th percentile of the reference draws',
              'matched_against_gaussian': fire([f'matched {i}' for i in range(draws)], 'gaussian'),
              'clouds': {c: fire([f'{c} {i}' for i in range(15)], 'matched') for c in CLOUDS[:3]},
              'power': {}}
    for c in TUNE_CASES:
        for s in (0.02, 0.1, 0.5):
            for d in (1.0, 1.8, 2.5, 3.0, 4.0, 6.0):
                keys = [f'{c}|{s}|{d}|{i}' for i in range(seeds)]
                record['power'][f'{c}|{s}|{d}'] = {'matched': fire(keys, 'matched'), 'uniform': fire(keys, 'uniform')}
    return _dump(out / 'tune.json', record)


REFIT_CELLS = [('one: general_particular', 'random', 0.5, 2.5), ('one: general_particular', 'random', 0.1, 4.0),
               ('four: main axis', 'random', 0.1, 2.5), ('four: main axis', 'clumped', 0.3, 1.8),
               ('two: against', 'random', 0.05, 3.0), ('one: prescriptive_descriptive', 'random', 0.3, 3.0)]


def refit(args, P=PARAMS, workers: int = 3, seeds: int = 3, draws: int = 300) -> dict:
    """Planted cells read as in part 2b: properties, bank and alpha fitted again to the planted scores."""
    out, props, calib = _out(args), _load(args, 'properties.json'), _load(args, 'calibration.json')
    bank = _bank_from([json.loads(line) for line in (out / 'bank.jsonl').read_text(encoding='utf-8').splitlines()[1:]])
    doc, _ = layout(props['doc_sizes'])
    header = {'calibration': ec.sha256(out / 'calibration.json'), 'params': P, 'code': code_hashes(), 'refit': [seeds, draws]}
    tasks = [_task(c, s) | {'key': f'refit {_task(c, s)["key"]}'} for c in REFIT_CELLS for s in range(seeds)]

    def work(t):
        rng = np.random.default_rng([P['seed'], FAMILY['refit'], t['index']])
        x = surrogate(props, rng)
        y, group = plant(x[:, :M], doc, move_of(t['case'], props), t['share'], t['distance'], t['layout'], rng)
        mine = fit_properties(np.column_stack([y, x[:, M]]), doc, P)
        own = {k: np.array(v) for k, v in _transpose([bank_draw(mine, P, i, 'refit') for i in range(draws)]).items()}
        fixed = assess(y, doc, 700000 + t['index'], bank, calib, P)
        again = assess(y, doc, 700000 + t['index'], own, calibrate(own), P)
        return {'key': t['key'], 'fixed': fixed['whole'], 'refit': again['whole'], 'fixed_fired': fixed['fired'],
                'refit_fired': again['fired']}
    rows = _spread(tasks, work, out / 'refit-draws.jsonl', header, workers)
    return _dump(out / 'refit.json', {'cells': [list(c) for c in REFIT_CELLS], 'seeds': seeds, 'draws': draws, 'rows': rows})


def _transpose(rows) -> dict:
    return {k: [r[k] for r in rows] for k in rows[0]}


# --- freeze and run -----------------------------------------------------------------------------------

def frozen_record(args, P) -> dict:
    out = Path(args['out'])
    return {'code': code_hashes(), 'rule': RULE, 'rule_text': RULE_TEXT, 'bounds': BOUNDS, 'params': P,
            'seeds': {'master': P['seed'], 'families': FAMILY}, 'space': args.get('space', 'document'),
            **_inputs(args), **{k: sha(out / f) for k, f in (('properties', 'properties.json'), ('bank', 'bank.jsonl'),
                                                            ('calibration', 'calibration.json'), ('power', 'power.json'))}}


def _belong(args, P) -> list[str]:
    """What does not belong together among properties, bank, calibration, power table and inputs."""
    out, wrong = Path(args['out']), []
    try:
        props, calib, table_ = (_load(args, n) for n in ('properties.json', 'calibration.json', 'power.json'))
    except SystemExit as e:
        return [str(e)]
    if props['inputs'] != _inputs(args) or props['space'] != args.get('space', 'document'):
        wrong.append('the properties come from other inputs or another space')
    if props.get('within_bounds') is not True:
        wrong.append('the surrogate fit is outside its bounds')
    if calib['properties_sha256'] != sha(out / 'properties.json') or calib['bank_sha256'] != sha(out / 'bank.jsonl'):
        wrong.append('the calibration belongs to another bank or other properties')
    if table_['calibration_sha256'] != sha(out / 'calibration.json'):
        wrong.append('the power table belongs to another calibration')
    if table_['code'] != code_hashes() or table_['params'] != P or calib['params'] != P:
        wrong.append('the power table or calibration was made with other code or parameters')
    return wrong


def freeze(args, P=PARAMS) -> dict:
    if (Path(args['out']) / 'metrics.json').exists():
        raise SystemExit('refused: a second freeze after run (metrics.json exists)')
    wrong = _belong(args, P)
    if wrong:
        raise SystemExit('refused: ' + '; '.join(wrong))
    record = frozen_record(args, P) | {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (Path(args['out']) / 'freeze.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(args, P) -> dict:
    path = Path(args['out']) / 'freeze.json'
    if not path.exists():
        raise SystemExit('refused: no freeze.json')
    old = json.loads(path.read_text(encoding='utf-8'))
    old.pop('frozen_at', None)
    new = frozen_record(args, P)
    differ = [k for k in new if json.loads(json.dumps(new[k])) != old.get(k)]
    if differ:
        raise SystemExit(f'refused: differs from freeze.json: {", ".join(differ)}')
    wrong = _belong(args, P)
    if wrong:
        raise SystemExit('refused: ' + '; '.join(wrong))
    return old


def run(args, P=PARAMS) -> dict:
    """Part 2b: the frozen rule on the real scores, ``run_seeds`` times; the mask rows are the anchors."""
    began = time.perf_counter()
    check_freeze(args, P)
    out = Path(args['out'])
    calib = _load(args, 'calibration.json')
    bank = _bank_from([json.loads(line) for line in (out / 'bank.jsonl').read_text(encoding='utf-8').splitlines()[1:]])
    v, units, info = scores(args, P)
    x, doc = st.standardise(v[:, :M]), units['doc']
    masks = np.atleast_2d(np.load(args['mask'])) if args.get('mask') else np.zeros((0, len(units['keep'])), bool)
    masks = masks[:, units['keep']].astype(bool)
    seeds = [assess(x, doc, 800000 + s, bank, calib, P) for s in range(P['run_seeds'])]
    p = {f: float(np.median([s['p'][f] for s in seeds])) for f in RULE['figures']}
    _, axes = figures(x, doc, 800000, P)
    anchors = [assess(x, doc, 810000 + i, bank, calib, P, m)['anchor'] for i, m in enumerate(masks)]
    record = {'units': len(x), 'reading': reading(p, axes, calib['alpha']), 'median_p': p,
              'seeds': [{'whole': s['whole'], 'fired': s['fired']} for s in seeds],
              'share_of_seeds': {r: float(np.mean([s['whole'] == r for s in seeds])) for r in READINGS},
              'anchor': anchors, 'peak_vectors': info['peak_vectors'],
              'freeze_sha256': ec.sha256(out / 'freeze.json'), 'seconds': time.perf_counter() - began}
    return _dump(out / 'metrics.json', record)


def directions(pairs_dir, pair_vectors, out) -> dict:
    """The four headline directions: normalised mean of (high - low) of the stored pair vectors."""
    from experiments import epistemic_dims as dm
    from experiments import epistemic_directions as ed
    pv = dm.PairVectors(pair_vectors)
    rows = {d: list(ec.read_jsonl(Path(pairs_dir) / f'{d}.jsonl')) for d in DIMS}
    np.save(out, np.stack([ed.direction(pv.diffs(rows[d])) for d in DIMS]))
    return {d: len(r) for d, r in rows.items()} | {'sha256': ec.sha256(out)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('directions', 'properties', 'tune', 'bank', 'power', 'refit', 'freeze', 'run'))
    ap.add_argument('--out', type=Path, help='private output directory')
    for name in ('--units', '--vectors', '--directions', '--mask', '--frame', '--pairs-dir', '--pair-vectors'):
        ap.add_argument(name, type=Path)
    ap.add_argument('--space', choices=SPACES, default='document')
    ap.add_argument('--workers', type=int, default=3, help='processes in total, one thread each')
    ns = vars(ap.parse_args(argv))
    cmd, workers = ns.pop('cmd'), ns.pop('workers')
    if cmd == 'directions':
        print(json.dumps(directions(ns['pairs_dir'], ns['pair_vectors'], ns['directions']), indent=1))
        return 0
    if cmd == 'properties':
        got = properties(ns)
        print(json.dumps({k: got[k] for k in ('units', 'within_bounds', 'correlation_error', 'autocorrelation_error',
                                              'quantile_error', 'peak_vectors')}, indent=1))
    elif cmd == 'tune':
        tune(ns, workers=workers)
    elif cmd == 'bank':
        got = bank_command(ns, workers=workers)
        print(json.dumps({k: got[k] for k in ('alpha', 'bank_alarm', 'check')}, indent=1))
    elif cmd == 'power':
        power(ns, workers=workers)
    elif cmd == 'refit':
        refit(ns, workers=workers)
    elif cmd == 'freeze':
        print(json.dumps(freeze(ns)['code'], indent=1))
    else:
        print(json.dumps(run(ns)['reading'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
