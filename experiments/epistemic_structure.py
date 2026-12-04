"""EP-04 structure check (D-026): do clusters remain on the five dimensions once topic is removed?

Caller: ``python -m experiments.epistemic_structure freeze|run --vectors V.npy --units U.jsonl
--pairs-dir DIR --out DIR`` (experiment code, not product code; numbers are LLM-built). ``freeze``
hashes code, pairs, vectors, units and model and stores the parameters and the reading rule;
``run`` refuses when any of them changed and writes numbers only, to ``--out/metrics.json``.

``power|describe ... --frozen RUN --out DIR`` (EP-14 part 1) say what that finished run can and
cannot show. They never repeat or change it: ``--frozen`` is only read, ``--out`` must lie elsewhere,
and both refuse when pairs, vectors, units, model, parameters or rule differ from its ``freeze.json``.
``power`` plants mixtures in the document-centred scores, and in a Gaussian with their covariance, and
applies the frozen rule to each; ``describe`` writes descriptive figures of the real scores.

Topic is never defined by principal components (audit 1: that deletes the dimensions). Variants:
``document`` subtracts the mean vector of the unit's document; ``subspace`` projects out the span of
all document means (area means lie in it); ``local`` subtracts the mean of the surrounding units,
the unit itself and units sharing a sentence with it excluded. All are linear, so removal is done on
the projections and equals projecting the residual vectors (residuals are not re-normalised).

Memory: vectors are memory-mapped and read in blocks; at most one block with its neighbours and one
centroid per document are held, plus the pair vectors of one dimension. Clustering sees the
5-dimensional scores.
"""
from __future__ import annotations

if __name__ == '__main__':  # parallel over processes, so one BLAS thread each; must precede numpy
    import os
    for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[_name] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_directions as ed
from experiments import epistemic_stats as es
from experiments.epistemic_markers import DIMENSIONS as DIMS

HERE = Path(__file__).resolve().parent
SPACES = ('raw', 'document', 'subspace', 'local', 'local_projected')
VARIANTS = ('document', 'subspace', 'local')  # the three that decide the overall reading
STATS = ('hopkins', 'silhouette', 'gap_gain', 'stability')
READINGS = ('structure remains', 'no structure beyond covariance', 'inconclusive')

PARAMS = {
    'seed': 313, 'window': 5, 'block': 8192, 'draws': 20, 'k_max': 8, 'restarts': 3, 'max_iter': 100,
    'fit': 5000, 'silhouette': 2000, 'gap_refs': 10, 'stability_seeds': 20, 'stability_fit': 4000,
    'held_out': 2000, 'hopkins_reference': 5000, 'hopkins_probes': 500, 'hopkins_repeats': 10,
    'dip_refs': 200}
RULE = {'silhouette_margin': 0.02, 'stability_min': 0.5, 'dip_p': 0.01, 'nmi_max': 0.1,
        'cluster_share': 0.5, 'area_lift': 1.5}
RULE_TEXT = {
    'best_k': 'The k from 2 to k_max with the highest mean silhouette of the real scores. Baselines '
        'are compared at the same k for gap gain (gap at k minus gap at 1) and stability, and at '
        'their own highest silhouette for silhouette. "Above" means above the highest draw.',
    'multimodal': 'At least one of the five dimensions has dip p <= dip_p against the uniform null.',
    'corpus_wide': 'Normalised mutual information of the clusters with document and with area are '
        'both below nmi_max, and no cluster takes more than cluster_share of its units from one '
        'document, or more than cluster_share from one area whose share is also at least area_lift '
        'times its share of all units.',
    'structure remains': 'All of: silhouette, gap gain and stability above every Gaussian '
        'draw, silhouette by more than silhouette_margin; stability at best_k at least '
        'stability_min; either multimodal, or silhouette (by the margin) and stability also above '
        'every draw of the matched-marginal baseline, so that skew or heavy tails alone do not '
        'count; silhouette above every shuffled-pole and every random-direction draw; corpus_wide.',
    'no structure beyond covariance': 'All of: not multimodal; silhouette not above the highest '
        'Gaussian draw by more than the margin; stability not above the highest Gaussian draw. '
        'Gap does not decide here: it reacts to skew and heavy tails without clusters.',
    'hopkins': 'Reported, never decisive. On synthetic data, before the freeze, one Gaussian in five '
        'dimensions already gave about 0.98 against the min-max box and two planted clusters on one '
        'dimension gave no more, so the figure cannot separate the cases.',
    'inconclusive': 'Anything else.',
    'overall': 'The reading shared by the variants document, subspace and local with the original '
        'directions; inconclusive when they differ. The spaces raw and local_projected and the '
        'one-dimensional tables are reported but do not decide.'}


# --- statistics -------------------------------------------------------------------------------

def distances(a, b) -> np.ndarray:
    d = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1) - 2 * a @ b.T
    return np.sqrt(np.maximum(d, 0))


def assign(x, centres) -> np.ndarray:
    return np.argmin((centres * centres).sum(axis=1) - 2 * x @ centres.T, axis=1)


def kmeans(x, k: int, seed: int, restarts: int, max_iter: int = 100) -> tuple[np.ndarray, float]:
    """Best of ``restarts`` Lloyd runs from k-means++ starts: (centres, within sum of squares)."""
    rng, best = np.random.default_rng(seed), (None, np.inf)
    for _ in range(restarts):
        centres = x[[rng.integers(len(x))]]
        near = ((x - centres[0]) ** 2).sum(axis=1)
        while len(centres) < k:
            total = near.sum()
            pick = rng.choice(len(x), p=near / total) if total > 0 else rng.integers(len(x))
            centres = np.vstack([centres, x[pick]])
            near = np.minimum(near, ((x - x[pick]) ** 2).sum(axis=1))
        labels = None
        for _ in range(max_iter):
            new = assign(x, centres)
            if labels is not None and np.array_equal(new, labels):
                break
            labels, size = new, np.bincount(new, minlength=k)
            sums = np.column_stack([np.bincount(new, c, k) for c in x.T])
            centres = np.where(size[:, None] > 0, sums / np.maximum(size, 1)[:, None], centres)
        inertia = float(((x - centres[assign(x, centres)]) ** 2).sum())
        if inertia < best[1]:
            best = centres, inertia
    return best


def silhouette(d, labels) -> float:
    """Mean silhouette from a full distance matrix; units alone in their cluster count 0."""
    k = int(labels.max()) + 1
    size = np.bincount(labels, minlength=k)
    if (size > 0).sum() < 2:
        return 0.0
    sums = d @ np.eye(k)[labels]
    at = np.arange(len(d))
    own = sums[at, labels] / np.maximum(size[labels] - 1, 1)
    other = np.where(size > 0, sums / np.maximum(size, 1), np.inf)
    other[at, labels] = np.inf
    other = other.min(axis=1)
    top = np.maximum(own, other)
    s = np.where((size[labels] > 1) & (top > 0), (other - own) / np.where(top > 0, top, 1), 0)
    return float(s.mean())


def hopkins(x, rng, P) -> float:
    """Mean over repeats; 0.5 for uniform data in the min-max box, towards 1 when points clump."""
    out, power = [], x.shape[1]
    for _ in range(P['hopkins_repeats']):
        ref = x[rng.choice(len(x), min(P['hopkins_reference'], len(x)), replace=False)]
        m = min(P['hopkins_probes'], len(ref) // 2)
        real = distances(ref[:m], ref)
        real[np.arange(m), np.arange(m)] = np.inf
        box = rng.uniform(ref.min(axis=0), ref.max(axis=0), (m, power))
        w, u = (real.min(axis=1) ** power).sum(), (distances(box, ref).min(axis=1) ** power).sum()
        out.append(u / (u + w))
    return float(np.mean(out))


def _hull(x, y) -> np.ndarray:
    """Indices of the greatest convex minorant of the points (x increasing)."""
    xs, ys, keep = x.tolist(), y.tolist(), []
    for i, (a, b) in enumerate(zip(xs, ys)):
        while len(keep) > 1:
            p, q = keep[-2], keep[-1]
            if (ys[q] - ys[p]) * (a - xs[q]) < (b - ys[q]) * (xs[q] - xs[p]):
                break
            keep.pop()
        keep.append(i)
    return np.array(keep)


def dip(x) -> float:
    """Hartigan and Hartigan (1985) dip: distance of the empirical CDF to the nearest unimodal one."""
    x, count = np.unique(np.asarray(x, float), return_counts=True)
    n = count.sum()
    high = np.cumsum(count) / n  # CDF from the right; ``low`` is its left limit
    low = high - count / n
    D = 1 / n
    while len(x) > 1:
        g, h = _hull(x, low), _hull(x, -high)
        gcm, lcm = np.interp(x, x[g], low[g]), np.interp(x, x[h], high[h])
        gap = lcm - gcm
        i, j = g[np.argmax(gap[g])], h[len(h) - 1 - np.argmax(gap[h][::-1])]
        if gap[j] > gap[i]:
            d, a, b = gap[j], g[g <= j][-1], j
        else:
            d, a, b = gap[i], i, h[h >= i][0]
        if d <= D:
            break
        D = max(D, (high - gcm)[:a + 1].max(), (lcm - low)[b:].max())
        if a == 0 and b == len(x) - 1:
            break
        x, low, high = x[a:b + 1], low[a:b + 1], high[a:b + 1]
    return float(D / 2)


def dip_null(n: int, refs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([dip(rng.uniform(size=n)) for _ in range(refs)])


def dip_p(value: float, null) -> float:
    return float((1 + (null >= value).sum()) / (1 + len(null)))


def _table(a, b) -> np.ndarray:
    a, b = (np.unique(v, return_inverse=True)[1] for v in (a, b))
    return np.bincount(a * (b.max() + 1) + b, minlength=(a.max() + 1) * (b.max() + 1)
                       ).reshape(a.max() + 1, -1).astype(float)


def adjusted_rand(a, b) -> float:
    t = _table(a, b)
    both, rows, cols, every = ((v * (v - 1) / 2).sum() for v in (t, t.sum(1), t.sum(0), t.sum()))
    chance = rows * cols / every
    top = (rows + cols) / 2
    return float((both - chance) / (top - chance)) if top > chance else 1.0


def nmi(a, b) -> float:
    """Mutual information over the arithmetic mean of the two entropies."""
    p = _table(a, b)
    p /= p.sum()

    def entropy(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()
    ha, hb = entropy(p.sum(1)), entropy(p.sum(0))
    return float(2 * (ha + hb - entropy(p)) / (ha + hb)) if ha + hb > 0 else 0.0


def standardise(x) -> np.ndarray:
    return (x - x.mean(axis=0)) / x.std(axis=0)


# --- topic removal ----------------------------------------------------------------------------

def neighbours(units, window: int) -> list[tuple[int, np.ndarray]]:
    """(offset, which units have a neighbour there): same document and no shared sentence."""
    doc, first, last = units['doc'], units['first'], units['last']
    out = []
    for k in range(1, window + 1):
        ok = np.zeros(len(doc), bool)
        ok[:-k] = (doc[:-k] == doc[k:]) & (last[:-k] < first[k:])
        back = np.zeros(len(doc), bool)
        back[k:] = ok[:-k]
        out += [(k, ok), (-k, back)]
    return out


def _local_mean(values, near, lo, hi, start):
    """Mean over the neighbours of rows lo:hi; ``values`` holds the rows from ``start`` on."""
    total, count = np.zeros((hi - lo, values.shape[1])), np.zeros(hi - lo)
    for offset, ok in near:
        rows = np.flatnonzero(ok[lo:hi])
        total[rows] += values[rows + lo + offset - start]
        count[rows] += 1
    return total, count


def _basis(m) -> np.ndarray:
    """Orthonormal columns spanning the rows of ``m``."""
    _, s, vt = np.linalg.svd(m, full_matrices=False)
    return vt[s > s[0] * 1e-6].T


def score_spaces(store, units, directions, window: int, block: int = PARAMS['block'],
                 reported: int | None = None) -> tuple[dict, dict]:
    """Scores of every unit on every direction in each space, and how much each removal took.

    ``local_projected`` uses directions with the document-mean span projected out. For the other
    two variants those directions give the ``subspace`` scores again, which is checked here."""
    doc, n, width = units['doc'], len(store), store.shape[1]
    n_docs, size = int(doc.max()) + 1, np.bincount(doc).astype(float)
    sums = np.zeros((n_docs, width))
    for i in range(0, n, block):
        part, at = np.asarray(store[i:i + block], float), doc[i:i + block]
        for d in np.unique(at):
            sums[d] += part[at == d].sum(axis=0)
    centroids, mean = sums / size[:, None], sums.sum(axis=0) / n
    span, centred = _basis(centroids), _basis(centroids - mean)
    D = np.asarray(directions, float)
    inside = D @ span
    kept = D - inside @ span.T
    norm = np.linalg.norm(kept, axis=1)
    kept /= norm[:, None]
    near, reported = neighbours(units, window), reported or len(D)
    raw, projected = np.empty((n, len(D))), np.empty((n, len(D)))
    squares, peak, alone = np.zeros(reported), 0, 0
    for i in range(0, n, block):
        hi, start = min(i + block, n), max(i - window, 0)
        part = np.asarray(store[start:min(hi + window, n)], float)
        peak = max(peak, len(part) + n_docs)
        raw[i:hi], projected[i:hi] = (part[i - start:hi - start] @ m.T for m in (D, kept))
        total, count = _local_mean(part, near, i, hi, start)
        alone += int((count == 0).sum())
        removed = (total / np.maximum(count, 1)[:, None] - mean)[count > 0]
        squares += ((removed @ D[:reported].T) ** 2 / (removed ** 2).sum(axis=1)[:, None]).sum(axis=0)

    def centre(x, m):
        return x - (centroids @ m.T)[doc]

    def local(x, m):
        total, count = _local_mean(x, near, 0, n, 0)
        fallback = (centroids @ m.T)[doc]  # a unit with no neighbour uses its document
        return x - np.where(count[:, None] > 0, total / np.maximum(count, 1)[:, None], fallback)
    spaces = {'raw': raw, 'document': centre(raw, D), 'subspace': projected * norm,
              'local': local(raw, D), 'local_projected': local(projected, kept)}
    same = np.abs(centre(projected, kept) - projected).max()
    var = raw[:, :reported].var(axis=0)
    info = {
        'variance_removed': {k: (1 - spaces[k][:, :reported].var(axis=0) / var).tolist()
                             for k in VARIANTS},
        'cosine_with_subspace': {
            'document': np.linalg.norm(D[:reported] @ centred, axis=1).tolist(),
            'subspace': np.linalg.norm(inside[:reported], axis=1).tolist(),
            'local_rms': np.sqrt(squares / (n - alone)).tolist()},
        'subspace_rank': {'document': centred.shape[1], 'subspace': span.shape[1]},
        'projected_identity_max_difference': float(same), 'units_without_neighbours': alone,
        'peak_vectors': peak}
    return spaces, info


# --- cluster figures and baselines ------------------------------------------------------------

def stability_split(doc, seed: int, P) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows to fit A, rows to fit B (disjoint random halves of the documents), held-out rows.

    The held-out units come from all documents and are in neither fit."""
    rng = np.random.default_rng([P['seed'], 1, seed])
    order, docs = rng.permutation(len(doc)), rng.permutation(np.unique(doc))
    held, rest = order[:P['held_out']], order[P['held_out']:]
    in_a = np.isin(doc[rest], docs[:len(docs) // 2])
    return rest[in_a][:P['stability_fit']], rest[~in_a][:P['stability_fit']], held


def matched_marginals(x, rng) -> np.ndarray:
    """Gaussian dependence with the correlations of ``x`` and exactly the marginals of ``x``."""
    z = rng.multivariate_normal(np.zeros(x.shape[1]), np.atleast_2d(np.cov(x.T)), len(x))
    return np.column_stack([np.sort(x[:, j])[es.ranks(z[:, j]).astype(int) - 1]
                            for j in range(x.shape[1])])


def figures(x, doc, P, how: str = 'real', draw: int = 0, null=None) -> dict:
    """All cluster figures of one score set; ``how`` first replaces it by a synthetic baseline."""
    rng = np.random.default_rng([P['seed'], 2, draw])
    if how == 'gaussian':
        x = rng.multivariate_normal(np.zeros(x.shape[1]), np.atleast_2d(np.cov(x.T)), len(x))
    elif how == 'matched':
        x = matched_marginals(x, rng)
    x = standardise(x)
    fit = x[rng.choice(len(x), min(P['fit'], len(x)), replace=False)]
    ks, opts = range(1, P['k_max'] + 1), (P['restarts'], P['max_iter'])
    fits = [kmeans(fit, k, k, *opts) for k in ks]
    sample = fit[:P['silhouette']]
    d = distances(sample, sample)
    sil = [silhouette(d, assign(sample, c)) for c, _ in fits[1:]]
    logs = np.empty((P['gap_refs'], len(ks)))
    for b in range(P['gap_refs']):
        box = rng.uniform(fit.min(axis=0), fit.max(axis=0), fit.shape)
        logs[b] = [np.log(kmeans(box, k, k, *opts)[1]) for k in ks]
    gap = logs.mean(axis=0) - np.log([w for _, w in fits])
    s = logs.std(axis=0) * np.sqrt(1 + 1 / P['gap_refs'])
    chosen = [k for k in ks[:-1] if gap[k - 1] >= gap[k] - s[k]]
    rand = np.empty((P['stability_seeds'], len(ks) - 1))
    for seed in range(P['stability_seeds']):
        a, b, held = stability_split(doc, seed, P)
        for k in ks[1:]:
            rand[seed, k - 2] = adjusted_rand(*(assign(x[held], kmeans(x[rows], k, seed, *opts)[0])
                                                for rows in (a, b)))
    best = int(np.argmax(sil)) + 2
    out = {'hopkins': hopkins(x, rng, P), 'silhouette': sil, 'silhouette_max': max(sil), 'best_k': best,
           'gap': gap.tolist(), 'gap_se': s.tolist(), 'gap_k': chosen[0] if chosen else P['k_max'],
           'stability': rand.mean(axis=0).tolist(), 'stability_min': rand.min(axis=0).tolist(),
           'centres': fits[best - 1][0].tolist()}
    if null is not None:
        out['dip'] = [dip(c) for c in x.T]
        out['dip_p'] = [dip_p(v, null) for v in out['dip']]
    return out


def _task(args):
    return figures(*args)


def _headline(f, k) -> dict:
    return {'hopkins': f['hopkins'], 'silhouette': f['silhouette_max'],
            'gap_gain': f['gap'][k - 1] - f['gap'][0], 'stability': f['stability'][k - 2]}


def compare(x, doc, P, others=None, null=None, mapper=map) -> dict:
    """Real figures next to the baselines; ``others``: {name: score sets of other directions}."""
    if null is None and x.shape[1] > 1:
        null = dip_null(len(x), P['dip_refs'], P['seed'])
    tasks = [('real', x, 'real', 0)]
    for how in ('gaussian', 'matched')[:1 if x.shape[1] == 1 else 2]:
        tasks += [(how, x, how, s + 1) for s in range(P['draws'])]
    for name, sets in (others or {}).items():
        tasks += [(name, y, 'real', s + 1) for s, y in enumerate(sets)]
    got = list(mapper(_task, [(y, doc, P, how, s, null) for _, y, how, s in tasks]))
    real, k = got[0], got[0]['best_k']
    head, base, above = _headline(real, k), {}, {}
    for name in dict.fromkeys(t[0] for t in tasks[1:]):
        rows = [f for t, f in zip(tasks, got) if t[0] == name]
        per = [_headline(f, k) for f in rows]
        base[name] = {s: {'mean': float(np.mean([p[s] for p in per])), 'min': min(p[s] for p in per),
                          'max': max(p[s] for p in per)} for s in STATS}
        base[name]['best_k'] = [f['best_k'] for f in rows]
        if null is not None:
            base[name]['dip_max'] = np.max([f['dip'] for f in rows], axis=0).tolist()
        above[name] = {s: bool(head[s] > base[name][s]['max']) for s in STATS}
    return {'real': real, 'headline': head, 'baselines': base, 'above': above}


def topic_check(x, centres, doc, area) -> dict:
    """Are the clusters documents or areas again? All units go to their nearest centre."""
    labels = assign(x, np.asarray(centres))
    names, codes = np.unique(area, return_inverse=True)
    corpus, clusters, wide = np.bincount(codes) / len(codes), [], True
    for c in range(len(centres)):
        mine = labels == c
        if not mine.any():
            continue
        in_doc = np.bincount(doc[mine]).max() / mine.sum()
        shares = np.bincount(codes[mine], minlength=len(names)) / mine.sum()
        top = int(np.argmax(shares))
        wide &= not (in_doc > RULE['cluster_share'] or (
            shares[top] > RULE['cluster_share'] and shares[top] >= RULE['area_lift'] * corpus[top]))
        clusters.append({'share_of_units': float(mine.mean()), 'largest_document_share': float(in_doc),
                         'largest_area': str(names[top]), 'largest_area_share': float(shares[top]),
                         'that_area_in_corpus': float(corpus[top]), 'mean_z': x[mine].mean(axis=0).tolist()})
    by_doc, by_area = nmi(labels, doc), nmi(labels, codes)
    return {'nmi_document': by_doc, 'nmi_area': by_area, 'clusters': clusters,
            'corpus_wide': bool(wide and max(by_doc, by_area) < RULE['nmi_max'])}


def reading(result, topic) -> str:
    """Apply ``RULE_TEXT`` to one space."""
    head, base, above = result['headline'], result['baselines'], result['above']

    def clear(name):
        return head['silhouette'] > base[name]['silhouette']['max'] + RULE['silhouette_margin']
    multimodal = min(result['real']['dip_p']) <= RULE['dip_p']
    if (all(above['gaussian'][s] for s in STATS if s != 'hopkins') and clear('gaussian')
            and head['stability'] >= RULE['stability_min']
            and (multimodal or (clear('matched') and above['matched']['stability']))
            and all(above[b]['silhouette'] for b in ('shuffled', 'random') if b in above)
            and topic['corpus_wide']):
        return READINGS[0]
    if not multimodal and not clear('gaussian') and not above['gaussian']['stability']:
        return READINGS[1]
    return READINGS[2]


def overall(readings) -> str:
    return readings[0] if len(set(readings)) == 1 else 'inconclusive'


# --- files, freeze, run -----------------------------------------------------------------------

def load_units(path) -> dict[str, np.ndarray]:
    """Document, area and first and last sentence number per unit; texts are not kept."""
    seen, rows = {}, []
    for u in ec.read_jsonl(path):
        at = [seen.setdefault(m, len(seen)) for m in u['members']]
        rows.append((u['doc'], u['area'], at[0], at[-1]))
    doc, area, first, last = zip(*rows)
    return {'doc': np.array(doc), 'area': np.array(area), 'first': np.array(first), 'last': np.array(last)}


def pair_directions(embedder, pairs_dir, draws: int, seed: int) -> np.ndarray:
    """Rows: the five directions, then per draw five shuffled-pole and five random ones."""
    full, shuffled = [], []
    for i, dim in enumerate(DIMS):
        rows = list(ec.read_jsonl(Path(pairs_dir) / f'{dim}.jsonl'))
        high, low = (ec.vectors(embedder, [r[k] for r in rows]).astype(float)
                     for k in ('pole_high', 'pole_low'))
        full.append(ed.direction(high - low))
        shuffled.append([ed.shuffled_direction(high - low, 1000 * i + s) for s in range(draws)])
    rand = np.random.default_rng([seed, 3]).normal(size=(draws, len(DIMS), len(full[0])))
    rand /= np.linalg.norm(rand, axis=2, keepdims=True)
    return np.vstack([full] + [np.vstack([[s[d] for s in shuffled], rand[d]]) for d in range(draws)])


def frozen_record(args, params) -> dict:
    model = Path(args['model_dir'])
    code = [HERE / f'epistemic_{n}.py' for n in ('structure', 'directions', 'stats', 'corpus', 'markers')]
    return {'code': {p.name: ec.sha256(p) for p in code},
            'pairs': {f'{d}.jsonl': ec.sha256(Path(args['pairs_dir']) / f'{d}.jsonl') for d in DIMS},
            'vectors_sha256': ec.sha256(args['vectors']), 'units_sha256': ec.sha256(args['units']),
            'model_sha256': {p.name: ec.sha256(p) for p in sorted(model.iterdir()) if p.is_file()},
            'params': params, 'rule': RULE, 'rule_text': RULE_TEXT}


def freeze(args, params=PARAMS) -> dict:
    record = frozen_record(args, params)
    record['frozen_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    Path(args['out']).mkdir(parents=True, exist_ok=True)
    (Path(args['out']) / 'freeze.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(args, params) -> None:
    path = Path(args['out']) / 'freeze.json'
    record = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    record.pop('frozen_at', None)
    if record != frozen_record(args, params):
        raise SystemExit('refused: no freeze, or code, pairs, vectors, units, model, parameters or '
                         'rule differ from freeze.json')


def _rounded(x):
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    return float(f'{x:.5g}') if isinstance(x, float) else x


def run(args, embedder, params=PARAMS, *, workers: int = 6) -> dict:
    """One frozen run; numbers only go to ``metrics.json``."""
    began, P = time.perf_counter(), params
    check_freeze(args, P)
    units, store = load_units(args['units']), np.load(args['vectors'], mmap_mode='r')
    if len(store) != len(units['doc']):
        raise SystemExit('refused: vectors and units differ in number')
    table = pair_directions(embedder, args['pairs_dir'], P['draws'], P['seed'])
    m, doc = len(DIMS), units['doc']
    spaces, info = score_spaces(store, units, table, P['window'], P['block'], reported=m)
    null, result = dip_null(len(store), P['dip_refs'], P['seed']), {}
    pool = (ProcessPoolExecutor(workers, mp_context=get_context('spawn')) if workers > 1
            else nullcontext())
    with pool as active:
        mapper = active.map if active else map
        for name in SPACES:
            x = standardise(spaces[name][:, :m])
            sets = {kind: [spaces[name][:, m * (1 + 2 * s + o):m * (2 + 2 * s + o)]
                           for s in range(P['draws'])] for o, kind in enumerate(('shuffled', 'random'))}
            joint = compare(x, doc, P, sets, null, mapper)
            topic = topic_check(x, joint['real']['centres'], doc, units['area'])
            result[name] = {
                'correlation': np.corrcoef(x.T).tolist(), 'joint': joint, 'topic': topic,
                'reading': reading(joint, topic),
                'per_dimension': {dim: compare(x[:, [j]], doc, P,
                                               {k: [y[:, [j]] for y in v] for k, v in sets.items()},
                                               None, mapper) for j, dim in enumerate(DIMS)
                                  if name in VARIANTS}}
            print(name, 'done', round(time.perf_counter() - began), flush=True)
    metrics = _rounded({
        'units': len(store), 'documents': int(doc.max()) + 1, 'removal': info, 'spaces': result,
        'dip_null_95': float(np.percentile(null, 95)),
        'reading': {v: result[v]['reading'] for v in SPACES}
        | {'overall': overall([result[v]['reading'] for v in VARIANTS])},
        'freeze_sha256': ec.sha256(Path(args['out']) / 'freeze.json'),
        'run_seconds': time.perf_counter() - began})
    (Path(args['out']) / 'metrics.json').write_text(json.dumps(metrics, indent=1, allow_nan=False),
                                                   encoding='utf-8')
    return metrics


# --- what the frozen rule can see (EP-14 part 1) ------------------------------------------------
# No function above this line changed after the R313 freeze (commit 3b97fa1); ``run`` uses nothing
# from this section.

SEPARATIONS = (1, 1.5, 2, 3, 4, 6)
NOTHING = 'nothing planted'
PLANTS = {  # dimensions that move and their signs; None: all five, signs of the main axis
    'one: prescriptive': {'prescriptive_descriptive': 1},
    'one: general': {'general_particular': 1},
    'two: along the axis': {'prescriptive_descriptive': 1, 'general_particular': 1},
    'two: against the axis': {'prescriptive_descriptive': 1, 'general_particular': -1},
    'five: main axis': None}
SHARES = {'50/50': 0.5, '10/90': 0.1}
CASES = tuple(f'{plant}, {share}' for plant in PLANTS for share in SHARES)
SHORT = dict(zip(READINGS, ('structure', 'none', 'inc.')))


def main_axis(x) -> tuple[float, np.ndarray]:
    """Largest eigenvalue of the correlation of ``x`` and its vector, turned to a positive sum."""
    values, vectors = np.linalg.eigh(np.corrcoef(x.T))
    v = vectors[:, -1]
    return float(values[-1]), v if v.sum() >= 0 else -v


def plant(x, case: str, separation: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Move a random group of the rows of ``x`` (standardised) by ``separation`` on each dimension of
    the case. The group depends on the seed and the share only. Returns the scores and the group."""
    if case == NOTHING:
        return x, np.zeros(len(x), bool)
    name, share = case.rsplit(', ', 1)
    move = (np.sign(main_axis(x)[1]) if PLANTS[name] is None
            else np.array([PLANTS[name].get(d, 0) for d in DIMS], float))
    group = np.zeros(len(x), bool)
    rng = np.random.default_rng([PARAMS['seed'], 4, seed])
    group[rng.choice(len(x), round(SHARES[share] * len(x)), replace=False)] = True
    return x + separation * group[:, None] * move, group


def lean_figures(x, doc, P, how='real', draw=0, null=None, k=None) -> dict:
    """``figures`` without what ``reading`` never looks at; what is computed is the same number.

    Same random streams, so equal to the last digit (tested). Left out, as NaN: Hopkins, the dip of
    baselines, and gap and stability at every k except the one compared (the best k of the real
    scores, ``k`` for a baseline)."""
    rng = np.random.default_rng([P['seed'], 2, draw])
    if how == 'gaussian':
        x = rng.multivariate_normal(np.zeros(x.shape[1]), np.atleast_2d(np.cov(x.T)), len(x))
    elif how == 'matched':
        x = matched_marginals(x, rng)
    x = standardise(x)
    fit = x[rng.choice(len(x), min(P['fit'], len(x)), replace=False)]
    opts = P['restarts'], P['max_iter']
    fits = [kmeans(fit, j, j, *opts) for j in range(1, P['k_max'] + 1)]
    sample = fit[:P['silhouette']]
    d = distances(sample, sample)
    sil = [silhouette(d, assign(sample, c)) for c, _ in fits[1:]]
    best = int(np.argmax(sil)) + 2
    k = k or best
    logs = np.empty((P['gap_refs'], 2))
    for b in range(P['gap_refs']):
        box = rng.uniform(fit.min(axis=0), fit.max(axis=0), fit.shape)
        logs[b] = [np.log(kmeans(box, j, j, *opts)[1]) for j in (1, k)]
    gap, stable = np.full(P['k_max'], np.nan), np.full(P['k_max'] - 1, np.nan)
    gap[[0, k - 1]] = logs.mean(axis=0) - np.log([fits[0][1], fits[k - 1][1]])
    rand = np.empty(P['stability_seeds'])
    for seed in range(P['stability_seeds']):
        a, b, held = stability_split(doc, seed, P)
        rand[seed] = adjusted_rand(*(assign(x[held], kmeans(x[rows], k, seed, *opts)[0])
                                     for rows in (a, b)))
    stable[k - 2] = rand.mean()
    out = {'hopkins': float('nan'), 'silhouette_max': max(sil), 'best_k': best, 'gap': gap.tolist(),
           'stability': stable.tolist(), 'centres': fits[best - 1][0].tolist(),
           'dip': [float('nan')] * x.shape[1]}
    if null is not None and how == 'real':
        out['dip'] = [dip(c) for c in x.T]
        out['dip_p'] = [dip_p(v, null) for v in out['dip']]
    return out


def lean_mapper(_, tasks) -> list[dict]:
    """Mapper for ``compare``: same headline and Gaussian baseline at a fraction of the time.

    The rule asks for the matched baseline only when no dimension has two modes and the scores are
    above every Gaussian draw; otherwise those draws are NaN, which no branch of ``reading`` meets."""
    real = lean_figures(*tasks[0])
    k, out = real['best_k'], [real]
    head, highest = _headline(real, k), dict.fromkeys(STATS, -np.inf)
    blank = {'hopkins': float('nan'), 'silhouette_max': float('nan'), 'best_k': k, 'centres': [],
             'gap': [float('nan')] * len(real['gap']), 'stability': [float('nan')] * len(real['stability']),
             'dip': [float('nan')] * len(real['dip'])}
    for task in tasks[1:]:
        if task[3] == 'matched' and (
                min(real['dip_p']) <= RULE['dip_p']
                or any(head[s] <= highest[s] for s in STATS if s != 'hopkins')):
            out.append(blank)
            continue
        got = lean_figures(*task, k=k)
        out.append(got)
        if task[3] == 'gaussian':
            highest = {s: max(highest[s], v) for s, v in _headline(got, k).items()}
    return out


def power_cell(x, doc, area, null, P, cell) -> dict:
    """The frozen rule on one planted data set; ``cell``: (base, case, separation, seed)."""
    base, case, separation, seed = cell
    if base == 'gaussian':
        rng = np.random.default_rng([P['seed'], 5, seed])
        x = standardise(rng.multivariate_normal(np.zeros(x.shape[1]), np.corrcoef(x.T), len(x)))
    y = standardise(plant(x, case, separation, seed)[0])
    got = compare(y, doc, P, None, null, lean_mapper)
    topic = topic_check(y, got['real']['centres'], doc, area)
    used = [s for s in STATS if s != 'hopkins']
    return {'base': base, 'case': case, 'separation': separation, 'seed': seed,
            'reading': reading(got, topic), 'best_k': got['real']['best_k'],
            'dip_p_min': min(got['real']['dip_p']), 'corpus_wide': topic['corpus_wide'],
            'headline': {s: got['headline'][s] for s in used},
            'gaussian_max': {s: got['baselines']['gaussian'][s]['max'] for s in used},
            'above': {s: got['above']['gaussian'][s] for s in used}}


def power_shares(cells) -> list[dict]:
    """Share of the seeds per reading, for every case, base and separation."""
    groups = {}
    for c in cells:
        groups.setdefault((c['case'], c['base'], c['separation']), []).append(c['reading'])
    return [{'case': case, 'base': base, 'separation': sep, 'seeds': len(got),
             'share': {r: got.count(r) / len(got) for r in READINGS}}
            for (case, base, sep), got in groups.items()]


def power_table(shares) -> str:
    """Markdown: number of seeds per reading; columns are the planted separations."""
    seps = sorted({s['separation'] for s in shares})
    at = {(s['case'], s['base'], s['separation']): s for s in shares}

    def text(s):
        return ', '.join(f'{SHORT[r]} {round(v * s["seeds"])}' for r, v in s['share'].items() if v) if s else '-'
    lines = ['| Planted | Base | ' + ' | '.join(f'{s:g} SD' for s in seps) + ' |',
             '| --- | --- |' + ' --- |' * len(seps)]
    for case, base in dict.fromkeys((s['case'], s['base']) for s in shares):
        lines.append(f'| {case} | {base} | '
                     + ' | '.join(text(at.get((case, base, s))) for s in seps) + ' |')
    return '\n'.join(lines)


def frozen_inputs(args, params) -> dict:
    """The stored metrics of the run in ``--frozen``; refuses other inputs or an ``--out`` inside it.

    Code hashes are not compared: this module has grown since the freeze."""
    frozen, out = Path(args['frozen']).resolve(), Path(args['out']).resolve()
    if frozen == out or frozen in out.parents:
        raise SystemExit('refused: --out lies in the frozen run')
    old = json.loads((frozen / 'freeze.json').read_text(encoding='utf-8'))
    new = frozen_record(args, params)
    differ = [k for k in new if k != 'code' and new[k] != old.get(k)]
    if differ:
        raise SystemExit(f'refused: differs from the frozen run: {", ".join(differ)}')
    metrics = json.loads((frozen / 'metrics.json').read_text(encoding='utf-8'))
    if metrics['freeze_sha256'] != ec.sha256(frozen / 'freeze.json'):
        raise SystemExit('refused: metrics.json belongs to another freeze')
    return metrics


def real_scores(args, embedder, P) -> tuple[dict, dict, dict]:
    """Units, scores on the five directions per space (read as ``run`` reads them), and removal info."""
    units, store = load_units(args['units']), np.load(args['vectors'], mmap_mode='r')
    spaces, info = score_spaces(store, units, pair_directions(embedder, args['pairs_dir'], 0, P['seed']),
                                P['window'], P['block'])
    return units, {k: standardise(v) for k, v in spaces.items()}, info


def _write(args, name, record) -> dict:
    record = _rounded(record)
    Path(args['out']).mkdir(parents=True, exist_ok=True)
    (Path(args['out']) / name).write_text(json.dumps(record, indent=1, allow_nan=False), encoding='utf-8')
    return record


def power(args, embedder, params=PARAMS, *, seeds: int = 3, workers: int = 4, cases=CASES,
          separations=SEPARATIONS) -> dict:
    """Planted mixtures under the frozen rule; numbers only, to ``power.json``."""
    began, P = time.perf_counter(), params
    frozen_inputs(args, P)
    units, spaces, info = real_scores(args, embedder, P)
    x = spaces['document']
    null = dip_null(len(x), P['dip_refs'], P['seed'])
    cells = [('gaussian', NOTHING, 0, s) for s in range(seeds)] + [('real', NOTHING, 0, 0)]
    cells += [(base, case, sep, s) for case in cases for base in ('gaussian', 'real')
              for sep in separations for s in range(seeds)]
    work = partial(power_cell, x, units['doc'], units['area'], null, P)
    pool = (ProcessPoolExecutor(workers, mp_context=get_context('spawn')) if workers > 1
            else nullcontext())
    got = []
    with pool as active:
        for c in (active.map if active else map)(work, cells):
            got.append(c)
            if len(got) % 20 == 0:
                print(len(got), 'of', len(cells), round(time.perf_counter() - began), flush=True)
    shares = power_shares(got)
    print(power_table(shares), flush=True)
    return _write(args, 'power.json', {
        'seeds': seeds, 'units': len(x), 'peak_vectors': info['peak_vectors'],
        'shares': shares, 'cells': got, 'run_seconds': time.perf_counter() - began})


def word_counts(path) -> np.ndarray:
    """Words per unit (split at white space); texts are not kept."""
    return np.array([len(u['text'].split()) for u in ec.read_jsonl(path)])


def length_figures(x, words) -> dict:
    """How much of the scores goes with log word count."""
    length = standardise(np.log(np.maximum(words, 1))[:, None])[:, 0]
    x = standardise(x)
    r = x.T @ length / len(x)
    return {'main_axis_correlation': float(np.corrcoef(x @ main_axis(x)[1], length)[0, 1]),
            'share_of_variance': (r ** 2).tolist(),
            'top_eigenvalue_without_length': main_axis(x - length[:, None] * r)[0]}


def autocorrelation(x, doc, lag: int) -> list[float]:
    """Correlation per column between units ``lag`` places apart in the same document."""
    at = np.flatnonzero(doc[:-lag] == doc[lag:])
    return [float(np.corrcoef(c[at], c[at + lag])[0, 1]) for c in x.T]


def single_reading(result, p: float, topic) -> str:
    """``reading`` for one dimension alone, whose dip was stored with the joint run.

    The frozen run has no matched baseline there because it would equal the data: never above."""
    head = result['headline']
    return reading({**result, 'real': {'dip_p': [p]},
                    'baselines': {**result['baselines'], 'matched': {s: {'max': v} for s, v in head.items()}},
                    'above': {**result['above'], 'matched': dict.fromkeys(head, False)}}, topic)


def describe(args, embedder, params=PARAMS) -> dict:
    """Descriptive figures of the real scores beside the frozen run; numbers only, ``describe.json``."""
    began, P = time.perf_counter(), params
    old = frozen_inputs(args, P)['spaces']
    units, spaces, info = real_scores(args, embedder, P)
    doc, out, worst = units['doc'], {}, 0.0
    null = dip_null(len(doc), P['dip_refs'], P['seed'])
    for name, x in spaces.items():
        joint = old[name]['joint']
        again = compare(x, doc, P, None, null, lean_mapper)
        for s in ('silhouette', 'gap_gain', 'stability'):
            pairs = [(again['headline'][s], joint['headline'][s])]
            pairs += [(again['baselines']['gaussian'][s][m], joint['baselines']['gaussian'][s][m])
                      for m in ('mean', 'min', 'max')]
            worst = max(worst, *(abs(a - b) for a, b in pairs))
        sil = [lean_silhouette(x, P, s) for s in range(P['draws'] + 1)]
        base = joint['baselines']['gaussian']
        out[name] = {
            'top_eigenvalue': main_axis(x)[0],
            'silhouette_samples': {'values': sil, 'mean': float(np.mean(sil)), 'sd': float(np.std(sil, ddof=1)),
                                   'min': min(sil), 'max': max(sil), 'stored': joint['headline']['silhouette'],
                                   'gaussian_mean': base['silhouette']['mean'],
                                   'gaussian_max': base['silhouette']['max'],
                                   'above_gaussian_max': sum(v > base['silhouette']['max'] for v in sil)},
            'stability': {'real': joint['headline']['stability'], 'gaussian_min': base['stability']['min'],
                          'gaussian_max': base['stability']['max']}}
    within = {k: np.array(info['variance_removed'][k]) for k in ('document', 'subspace')}
    return _write(args, 'describe.json', {
        'dimensions': list(DIMS), 'largest_difference_from_frozen_run': worst, 'spaces': out,
        'length_document_space': length_figures(spaces['document'], word_counts(args['units'])),
        'autocorrelation': {v: {str(lag): autocorrelation(spaces[v], doc, lag) for lag in (1, 5, 20)}
                            for v in ('document', 'local')},
        'within_document_variance_removed_by_span':
            (1 - (1 - within['subspace']) / (1 - within['document'])).tolist(),
        'single_dimension_reading': {v: {d: single_reading(
            old[v]['per_dimension'][d], old[v]['joint']['real']['dip_p'][j],
            topic_check(spaces[v][:, [j]], old[v]['per_dimension'][d]['real']['centres'], doc, units['area']))
            for j, d in enumerate(DIMS)} for v in VARIANTS},
        'peak_vectors': info['peak_vectors'], 'run_seconds': time.perf_counter() - began})


def lean_silhouette(x, P, draw: int) -> float:
    """``silhouette_max`` of ``figures`` on the real scores, with the sample of another draw."""
    x, rng = standardise(x), np.random.default_rng([P['seed'], 2, draw])
    fit = x[rng.choice(len(x), min(P['fit'], len(x)), replace=False)]
    sample = fit[:P['silhouette']]
    d = distances(sample, sample)
    return max(silhouette(d, assign(sample, kmeans(fit, k, k, P['restarts'], P['max_iter'])[0]))
               for k in range(2, P['k_max'] + 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cmd', choices=('freeze', 'run', 'power', 'describe'))
    for name in ('--vectors', '--units', '--pairs-dir', '--out'):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, default=Path.home() / '.cache/embed-write/models/bge-m3')
    ap.add_argument('--workers', type=int, default=6, help='processes, one thread each')
    ap.add_argument('--frozen', type=Path, help='directory of the finished run (power, describe)')
    ap.add_argument('--seeds', type=int, default=3, help='planted seeds per cell (power)')
    ns = vars(ap.parse_args(argv))
    cmd, workers, seeds = ns.pop('cmd'), ns.pop('workers'), ns.pop('seeds')
    if cmd in ('power', 'describe') and ns['frozen'] is None:
        ap.error(f'{cmd} needs --frozen')
    if cmd == 'freeze':
        print(json.dumps(freeze(ns)['code'], indent=1))
    elif cmd == 'power':
        power(ns, ec.bge_m3(ns['model_dir'], threads=workers), seeds=seeds, workers=workers)
    elif cmd == 'describe':
        print(json.dumps(describe(ns, ec.bge_m3(ns['model_dir'], threads=workers)), indent=1))
    else:
        metrics = run(ns, ec.bge_m3(ns['model_dir'], threads=workers), workers=workers)
        print(json.dumps({'reading': metrics['reading'], 'seconds': metrics['run_seconds']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
