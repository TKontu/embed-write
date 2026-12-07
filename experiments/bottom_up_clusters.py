"""BU-01: bottom-up clusters of the vectors with topic removed, read against position (no provider call, no labels).

Caller: its own command line; unwired by design (the row's reading goes to the planner; no product path reads it)::

    OMP_NUM_THREADS=2 python -m experiments.bottom_up_clusters run --root ROOT --membership M --out OUT

``ROOT`` is the private output folder holding ``epistemic-corpus-v3`` and ``epistemic-dims`` (loader
``moves_inventory._paths``); ``M`` is MV-12's ``membership.jsonl``; ``OUT`` is private and must not exist.
Writes ``results.json`` (counts and figures only) and ``nearest.private.json`` (ids of the 20 read-half units nearest
each deciding-configuration centre; private, never copied to git).

Criteria are frozen in row BU-01 of ``docs/todo-09-corpus.md``. Choices this file makes where the row is silent,
fixed before the run:

* Unit order: sentences in frame order within the document; paragraphs in source order (MV-12 ``paragraph``) within
  the document; the local window never crosses documents. A paragraph's vector is the mean of its population
  sentence vectors; its length is the sum of its population sentences' words (lower-cased letter runs, as in
  ``placement_recovery.tokens``).
* ``document`` removes the mean of the document's population units at that level (the unit included). Every
  variant, ``raw`` included, scales the rows to unit length; k-means is spherical (cosine): k-means++ start on
  ``1 - cos`` from the seed, at most 100 iterations, inertia the sum of ``1 - cos``. Units no variant keeps are
  dropped from that variant only (counted).
* ``confined`` (read for T1 and P1 only): the mean of all other population units of the unit's paragraph (sentence
  level) or section (paragraph level); a unit alone there is dropped (counted).
* Length bins: edges at the ``inverted_cdf`` quantiles j/8 of the fit half's lengths at that level; a length equal
  to an edge goes to the lower bin.
* Shuffles: for each target, in the order T1, T2, P1, P2, one generator seeded 20261207 permutes the target labels
  of the read-half units eligible for it, inside the stated unit, before any no-neighbour unit is dropped; a dropped
  unit's shuffled label is then left out with it. The same shuffles serve the cluster and the rival and every
  variant and k. Resamples: one draw of 2000 x n read documents (seed 20261207) for every figure.
* Boundary check: ``boundary_check`` runs the row's synthetic case (a new topic at every paragraph and section
  boundary, no position signal) with this code; it "holds" when the deciding intervals of T1 and P1 under ``local``
  both include 0. Its outcome sets the reading precedence of T1 and P1 as the row states.

Memory: vectors memory-mapped, one document at a time (two passes: fit half, then read half). Kept: the fit half's
residuals as float32 for the four variants of both levels (about 4 x fit sentences x dim x 4 bytes, ~230 MB at
~14k sentences and 1024 dimensions), one row of numbers per unit, per-document count tables of
(1000 + 1) x documents x k x 3 per figure, and the shuffled labels (1000 x units, int8). Standard library and numpy.
Machine-computed; no expert judgment; clusters are read by no one.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments.membership import read_membership
from experiments.moves_inventory import _paths
from experiments.placement_recovery import _documents, tokens

SEED = 20261207
N_SHUFFLES, N_DRAWS = 1000, 2000
WINDOW, MIN_SIZE, BINS, NEAREST = 5, 3, 8, 20
KS = (8, 16)
DECIDING_K = 8
FLOOR = 0.01
LEVEL_DECIDING, LEVEL_BESIDE = 98.75, 95.0
TARGETS = {'sentence': ('T1', 'T2'), 'paragraph': ('P1', 'P2')}
EDGE_TARGET = {'sentence': 'T1', 'paragraph': 'P1'}
VARIANTS = {lvl: ('local', 'document', 'raw', 'confined') for lvl in TARGETS}
PASS, FAIL = 'clusters line up with position', 'no line-up shown'
BOUNDARY = 'not separable from a boundary effect'
LABEL = 'machine-built clusters, one split, no one has read the clusters'
MEMBERSHIP_SHA = 'defcdbd94530f4bf121ae66277e4d2784cab92701143e16f51260c9de13b4b01'
VECTORS_SHA = '5e94f8d64bc3fb467b8b12b57a4bb7155a084742fa8bc039b6d331ea6226794d'
EXPECTED = {'sentences': 28379, 'paragraphs': 6138, 'documents': 65, 'sections_3plus': 799,
            'paragraphs_in_sections_3plus': 4580}


# --- split, removal, clusters --------------------------------------------------------------------------------------

def split_documents(meta) -> tuple:
    """(fit, read) document sets: within each area, in ascending id, the 1st, 3rd, ... go to the fit half."""
    by_area = defaultdict(list)
    for d, a in meta:
        by_area[a].append(d)
    fit, read = set(), set()
    for docs in by_area.values():
        for i, d in enumerate(sorted(docs)):
            (fit if i % 2 == 0 else read).add(d)
    return fit, read


def unit_rows(A) -> np.ndarray:
    A = np.asarray(A, np.float64)
    n = np.linalg.norm(A, axis=-1, keepdims=True)
    return A / np.where(n == 0, 1, n)


def local_residuals(V, doc, window: int = WINDOW) -> tuple:
    """Each row minus the mean of up to ``window`` rows before and after it in the same document, itself left out."""
    V, doc = np.asarray(V, np.float64), np.asarray(doc)
    R, kept = np.zeros_like(V), np.zeros(len(V), bool)
    for i in range(len(V)):
        lo, hi = max(0, i - window), min(len(V), i + window + 1)
        nb = [j for j in range(lo, hi) if j != i and doc[j] == doc[i]]
        if nb:
            R[i], kept[i] = V[i] - V[nb].mean(axis=0), True
    return unit_rows(R), kept


def _group_residuals(V, group) -> tuple:
    V, group = np.asarray(V, np.float64), np.asarray(group)
    _, inv, cnt = np.unique(group, return_inverse=True, return_counts=True)
    sums = np.zeros((len(cnt), V.shape[1]))
    np.add.at(sums, inv, V)
    return V, inv, cnt, sums


def document_residuals(V, doc) -> tuple:
    V, inv, cnt, sums = _group_residuals(V, doc)
    return unit_rows(V - sums[inv] / cnt[inv][:, None]), np.ones(len(V), bool)


def confined_residuals(V, group) -> tuple:
    """Each row minus the mean of the other rows of its group; a row alone in its group is dropped."""
    V, inv, cnt, sums = _group_residuals(V, group)
    kept = cnt[inv] > 1
    others = (sums[inv] - V) / np.maximum(cnt[inv] - 1, 1)[:, None]
    return unit_rows(np.where(kept[:, None], V - others, 0)), kept


def assign(X, C) -> np.ndarray:
    return np.argmax(np.asarray(X) @ np.asarray(C).T, axis=1)


def kmeans_fit(X, k, restarts=10, seed=SEED, iters=100) -> np.ndarray:
    """Spherical k-means on unit rows; restart r seeded ``seed + r``; the lowest inertia (sum of 1 - cos) kept."""
    X = np.asarray(X, np.float64)
    best, best_inertia = None, np.inf
    for r in range(restarts):
        rng = np.random.default_rng(seed + r)
        idx = [int(rng.integers(len(X)))]
        dist = 1 - X @ X[idx[0]]
        for _ in range(1, k):
            w = np.clip(dist, 0, None) ** 2
            j = int(rng.choice(len(X), p=w / w.sum())) if w.sum() > 0 else int(rng.integers(len(X)))
            idx.append(j)
            dist = np.minimum(dist, 1 - X @ X[j])
        C = X[idx].copy()
        lab = None
        for _ in range(iters):
            new = assign(X, C)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for c in range(k):
                m = lab == c
                if m.any():
                    C[c] = unit_rows(X[m].sum(axis=0))
        lab = assign(X, C)
        inertia = float((1 - (X * C[lab]).sum(axis=1)).sum())
        if inertia < best_inertia:
            best, best_inertia = C, inertia
    return best


def length_edges(lengths) -> np.ndarray:
    return np.quantile(np.asarray(lengths, float), [j / BINS for j in range(1, BINS)], method='inverted_cdf')


def bin_of(lengths, edges) -> np.ndarray:
    return np.searchsorted(edges, np.asarray(lengths, float), side='left')


# --- targets, shuffles, figures ------------------------------------------------------------------------------------

def edge(i: int, n: int) -> int:
    return 0 if i == 0 else 2 if i == n - 1 else 1


def third(i: int, n: int) -> int:
    return (3 * i) // n


def draw_shuffles(y, group, n: int, rng) -> np.ndarray:
    """``n`` permutations of ``y`` inside each group (int8 rows)."""
    y, group = np.asarray(y), np.asarray(group)
    order = np.argsort(group, kind='stable')
    out = np.empty((n, len(y)), np.int8)
    for s in range(n):
        perm = np.lexsort((rng.random(len(y)), group))
        out[s, order] = y[perm]
    return out


def count_tables(c, y, y_shuf, doc, n_docs: int, k: int, classes: int = 3) -> np.ndarray:
    """(1 + shuffles) x documents x k x classes counts; row 0 is the observed target."""
    Y = np.vstack([np.asarray(y)[None, :], y_shuf]).astype(np.int64)
    base = np.asarray(doc, np.int64) * k * classes + np.asarray(c, np.int64) * classes
    s = np.arange(len(Y), dtype=np.int64)[:, None] * (n_docs * k * classes)
    flat = (s + base[None, :] + Y).ravel()
    return np.bincount(flat, minlength=len(Y) * n_docs * k * classes).reshape(len(Y), n_docs, k, classes)


def share(T) -> np.ndarray:
    """Mutual information over the target's entropy, over the last two axes (cluster x target)."""
    T = np.asarray(T, float)
    N = T.sum(axis=(-2, -1), keepdims=True)
    p = T / np.where(N == 0, 1, N)
    pc, py = p.sum(axis=-1, keepdims=True), p.sum(axis=-2, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        mi = np.where(p > 0, p * np.log(p / (pc * py)), 0).sum(axis=(-2, -1))
        hy = -np.where(py > 0, py * np.log(py), 0).sum(axis=(-2, -1))
    return np.where(hy > 0, mi / np.where(hy > 0, hy, 1), 0.0)


def resample_weights(n_docs: int, n_draws: int, seed: int = SEED) -> np.ndarray:
    idx = np.random.default_rng(seed).integers(0, n_docs, (n_draws, n_docs))
    return np.stack([np.bincount(r, minlength=n_docs) for r in idx]).astype(float)


def figures(tables, W, chunk: int = 20) -> tuple:
    """(point, observed share, shuffle mean, per-resample figures) for one set of per-document tables."""
    S1, D = tables.shape[:2]
    flat = tables.transpose(1, 0, 2, 3).reshape(D, -1).astype(float)
    pt = share(flat.sum(axis=0).reshape(S1, *tables.shape[2:]))
    draws = []
    for a in range(0, len(W), chunk):
        U = share((W[a:a + chunk] @ flat).reshape(-1, S1, *tables.shape[2:]))
        draws.append(U[:, 0] - U[:, 1:].mean(axis=1))
    return float(pt[0] - pt[1:].mean()), float(pt[0]), float(pt[1:].mean()), np.concatenate(draws)


def _ci(x, level) -> list:
    a = (100 - level) / 2
    return [float(np.percentile(x, a)), float(np.percentile(x, 100 - a))]


def judge(cl, rv, W) -> dict:
    fc, sc, mc, dc = figures(cl, W)
    fr, sr, mr, dr = figures(rv, W)
    diff = dc - dr
    out = {'cluster': {'figure': fc, 'share': sc, 'shuffle_mean': mc,
                       'ci_deciding': _ci(dc, LEVEL_DECIDING), 'ci95': _ci(dc, LEVEL_BESIDE)},
           'rival': {'figure': fr, 'share': sr, 'shuffle_mean': mr,
                     'ci_deciding': _ci(dr, LEVEL_DECIDING), 'ci95': _ci(dr, LEVEL_BESIDE)},
           'difference': {'point': fc - fr, 'ci_deciding': _ci(diff, LEVEL_DECIDING), 'ci95': _ci(diff, LEVEL_BESIDE)}}
    ci, dci = out['cluster']['ci_deciding'], out['difference']['ci_deciding']
    out['kill'] = {'cluster_interval_includes_0': ci[0] <= 0 <= ci[1], 'figure_under_0.01': fc < FLOOR,
                   'difference_interval_includes_or_below_0': dci[0] <= 0}
    out['killed'] = any(out['kill'].values())
    out['reading'] = FAIL if out['killed'] else PASS
    return out


def readings(local: dict, confined: dict, boundary_holds: bool) -> dict:
    """Per-target reading of the deciding configuration (k = 8) with the row's precedence for T1 and P1."""
    out = {}
    for t, r in local.items():
        if t not in ('T1', 'P1'):
            out[t] = FAIL if r['killed'] else PASS
        elif not boundary_holds:
            out[t] = FAIL if confined[t]['killed'] else PASS
        else:
            out[t] = FAIL if r['killed'] else BOUNDARY if confined[t]['killed'] else PASS
    return out


def row_reading(per_target: dict) -> str:
    passed = [t for t in ('T1', 'T2', 'P1', 'P2') if per_target.get(t) == PASS]
    if not passed:
        return f'no line-up shown on any target; {LABEL}'
    weak = ' (weak: one target alone)' if len(passed) == 1 else ''
    return f'clusters line up with position on {", ".join(passed)}{weak}; {LABEL}'


# --- pipeline ------------------------------------------------------------------------------------------------------

def doc_levels(d) -> dict:
    """Units, targets, shuffle groups and lengths of one document at both levels."""
    V = np.asarray(d['vecs'], np.float64)
    para, sect, words, doc = list(d['para']), list(d['sect']), list(d['words']), d['doc']
    n = len(V)
    p_order = list(dict.fromkeys(para))
    p_index = {p: i for i, p in enumerate(p_order)}
    p_rows = defaultdict(list)
    for i, p in enumerate(para):
        p_rows[p].append(i)
    s_sent, s_par = defaultdict(list), defaultdict(list)
    for i, s in enumerate(sect):
        s_sent[s].append(i)
    p_sect = [sect[p_rows[p][0]] for p in p_order]
    for j, s in enumerate(p_sect):
        s_par[s].append(j)
    T1, T2 = np.full(n, -1), np.full(n, -1)
    for rows in p_rows.values():
        for r, i in enumerate(rows):
            T1[i] = edge(r, len(rows))
    for rows in s_sent.values():
        if len(rows) >= 2 * MIN_SIZE:
            for r, i in enumerate(rows):
                T2[i] = third(r, len(rows))
    m = len(p_order)
    P1, P2 = np.full(m, -1), np.array([third(j, m) for j in range(m)])
    for rows in s_par.values():
        if len(rows) >= MIN_SIZE:
            for r, j in enumerate(rows):
                P1[j] = edge(r, len(rows))
    sent = {'V': V, 'confine': np.array([p_index[p] for p in para]), 'words': np.array(words),
            'ids': list(d['ids']), 'y': {'T1': T1, 'T2': T2},
            'g': {'T1': [f'{doc}\x1f{p}' for p in para], 'T2': [f'{doc}\x1f{s}' for s in sect]}}
    sec_ids = {s: i for i, s in enumerate(dict.fromkeys(p_sect))}
    par = {'V': np.stack([V[p_rows[p]].mean(axis=0) for p in p_order]),
           'confine': np.array([sec_ids[s] for s in p_sect]),
           'words': np.array([sum(words[i] for i in p_rows[p]) for p in p_order]),
           'ids': [[doc, p_sect[j], p] for j, p in enumerate(p_order)], 'y': {'P1': P1, 'P2': P2},
           'g': {'P1': [f'{doc}\x1f{s}' for s in p_sect], 'P2': [doc] * m}}
    return {'sentence': sent, 'paragraph': par}


def residuals(u: dict, variant: str) -> tuple:
    n = len(u['V'])
    if variant == 'local':
        return local_residuals(u['V'], np.zeros(n))
    if variant == 'document':
        return document_residuals(u['V'], np.zeros(n))
    if variant == 'raw':
        return unit_rows(u['V']), np.ones(n, bool)
    return confined_residuals(u['V'], u['confine'])


def _merge_nearest(best, scores, ids):
    """Running top-NEAREST per centre: ``best`` is a list of (score, id) lists."""
    for c in range(scores.shape[1]):
        cand = best[c] + [(float(scores[i, c]), ids[i]) for i in np.argsort(-scores[:, c])[:NEAREST]]
        best[c] = sorted(cand, key=lambda x: -x[0])[:NEAREST]


def analyse(meta, docs_of, n_shuffles: int = N_SHUFFLES, n_draws: int = N_DRAWS, ks=KS, variants=None,
            keep_nearest: bool = False) -> dict:
    """``meta``: (doc, area) pairs; ``docs_of(set)`` yields document dicts (doc, area, vecs, para, sect, words, ids)
    for those documents, one at a time."""
    variants = variants or VARIANTS
    fit, read = split_documents(meta)
    counts = {'documents': {'fit': len(fit), 'read': len(read)}}
    # pass 1: fit half
    fit_R = {lvl: {v: [] for v in variants[lvl]} for lvl in TARGETS}
    fit_words = {lvl: [] for lvl in TARGETS}
    fit_units = dict.fromkeys(TARGETS, 0)
    fit_drop = {lvl: dict.fromkeys(variants[lvl], 0) for lvl in TARGETS}
    for d in docs_of(fit):
        for lvl, u in doc_levels(d).items():
            fit_units[lvl] += len(u['V'])
            fit_words[lvl].extend(u['words'].tolist())
            for v in variants[lvl]:
                R, kept = residuals(u, v)
                fit_R[lvl][v].append(R[kept].astype(np.float32))
                fit_drop[lvl][v] += int((~kept).sum())
    fitted = {}
    for lvl in TARGETS:
        cents = {}
        for v in variants[lvl]:
            X = np.concatenate(fit_R[lvl][v]).astype(np.float64)
            cents[v] = {k: kmeans_fit(X, k) for k in ks}
        fitted[lvl] = {'centres': cents, 'edges': length_edges(fit_words[lvl])}
        fit_R[lvl] = None
    # pass 2: read half
    read_order = sorted(read)
    doc_ix = {d: i for i, d in enumerate(read_order)}
    rows = {lvl: {'doc': [], 'words': [], 'y': defaultdict(list), 'g': defaultdict(list),
                  'lab': {(v, k): [] for v in variants[lvl] for k in ks}} for lvl in TARGETS}
    nearest = {(lvl, v): [[] for _ in range(DECIDING_K)] for lvl in TARGETS for v in ('local', 'confined')
               if keep_nearest and v in variants[lvl] and DECIDING_K in ks}
    read_drop = {lvl: dict.fromkeys(variants[lvl], 0) for lvl in TARGETS}
    for d in docs_of(read):
        for lvl, u in doc_levels(d).items():
            r = rows[lvl]
            n = len(u['V'])
            r['doc'].extend([doc_ix[d['doc']]] * n)
            r['words'].extend(u['words'].tolist())
            for t in TARGETS[lvl]:
                r['y'][t].extend(u['y'][t].tolist())
                r['g'][t].extend(u['g'][t])
            for v in variants[lvl]:
                R, kept = residuals(u, v)
                read_drop[lvl][v] += int((~kept).sum())
                for k in ks:
                    C = fitted[lvl]['centres'][v][k]
                    r['lab'][(v, k)].extend(np.where(kept, assign(R, C), -1).tolist())
                if (lvl, v) in nearest:
                    C = fitted[lvl]['centres'][v][DECIDING_K]
                    _merge_nearest(nearest[(lvl, v)], R[kept] @ C.T, [u['ids'][i] for i in np.flatnonzero(kept)])
    counts['units'] = {lvl: {'fit': fit_units[lvl], 'read': len(rows[lvl]['doc'])} for lvl in TARGETS}
    counts['dropped_no_neighbour'] = {lvl: {v: {'fit': fit_drop[lvl][v], 'read': read_drop[lvl][v]}
                                            for v in variants[lvl]} for lvl in TARGETS}
    # figures
    D = len(read_order)
    W = resample_weights(D, n_draws)
    rng = np.random.default_rng(SEED)
    levels = {lvl: {v: {str(k): {} for k in ks} for v in variants[lvl]} for lvl in TARGETS}
    counts['eligible_read_units'] = {}
    for lvl in TARGETS:
        r = rows[lvl]
        doc, words = np.array(r['doc']), np.array(r['words'])
        bins = bin_of(words, fitted[lvl]['edges'])
        for t in TARGETS[lvl]:
            y = np.array(r['y'][t])
            E = y >= 0
            _, g = np.unique(np.array(r['g'][t], dtype=object)[E].astype(str), return_inverse=True)
            Ysh = draw_shuffles(y[E], g, n_shuffles, rng)
            counts['eligible_read_units'][t] = int(E.sum())
            for v in variants[lvl]:
                if v == 'confined' and t != EDGE_TARGET[lvl]:
                    continue
                for k in ks:
                    c = np.array(r['lab'][(v, k)])[E]
                    kept = c >= 0
                    cl = count_tables(c[kept], y[E][kept], Ysh[:, kept], doc[E][kept], D, k)
                    rv = count_tables(bins[E][kept], y[E][kept], Ysh[:, kept], doc[E][kept], D, BINS)
                    res = judge(cl, rv, W)
                    res['units'] = int(kept.sum())
                    res['eligible_dropped'] = int((~kept).sum())
                    levels[lvl][v][str(k)][t] = res
    out = {'levels': levels, 'fitted': fitted, 'counts': counts, 'split': {'fit': sorted(fit), 'read': read_order}}
    if keep_nearest:
        out['nearest'] = {f'{lvl}/{v}/k{DECIDING_K}': [[i for _, i in best] for best in tops]
                          for (lvl, v), tops in nearest.items()}
    return out


def boundary_documents(seed: int = SEED, n_docs: int = 24, dim: int = 32) -> list:
    """The row's boundary case: a new topic at every paragraph and section boundary, no position signal."""
    rng = np.random.default_rng(seed)
    docs = []
    for d in range(n_docs):
        vecs, para, sect, words, ids = [], [], [], [], []
        p_no = 0
        for s in range(int(rng.integers(3, 6))):
            st = rng.normal(size=dim) * 3
            for _ in range(int(rng.integers(3, 6))):
                pt = rng.normal(size=dim) * 3
                for _ in range(int(rng.integers(3, 7))):
                    vecs.append(st + pt + rng.normal(size=dim) * 0.1)
                    para.append(p_no)
                    sect.append(s)
                    words.append(int(rng.integers(5, 40)))
                    ids.append(len(ids))
                p_no += 1
        docs.append({'doc': f'b{d:02d}', 'area': f'a{d % 2}', 'vecs': np.array(vecs), 'para': para, 'sect': sect,
                     'words': words, 'ids': ids})
    return docs


def boundary_check(n_shuffles: int = N_SHUFFLES, n_draws: int = N_DRAWS) -> dict:
    docs = boundary_documents()
    res = analyse([(d['doc'], d['area']) for d in docs], lambda keep: (d for d in docs if d['doc'] in keep),
                  n_shuffles, n_draws, ks=(DECIDING_K,), variants={lvl: ('local', 'confined') for lvl in TARGETS})
    out = {}
    for lvl, t in EDGE_TARGET.items():
        for v in ('local', 'confined'):
            out[f'{t}_{v}_ci_deciding'] = res['levels'][lvl][v][str(DECIDING_K)][t]['cluster']['ci_deciding']
    out['holds'] = all(out[f'{t}_local_ci_deciding'][0] <= 0 <= out[f'{t}_local_ci_deciding'][1] for t in ('T1', 'P1'))
    return out


# --- run -----------------------------------------------------------------------------------------------------------

def population(membership) -> dict:
    member = {}
    for r in read_membership(membership):
        if r['paragraph_size_frame'] >= MIN_SIZE:
            member[r['sentence_id']] = (r['doc_id'], r['section_key'], r['paragraph'])
    return member


def derived_counts(member) -> dict:
    paras = set(member.values())
    per_sec = defaultdict(int)
    for d, s, _ in paras:
        per_sec[(d, s)] += 1
    big = [n for n in per_sec.values() if n >= MIN_SIZE]
    return {'sentences': len(member), 'paragraphs': len(paras), 'documents': len({p[0] for p in paras}),
            'sections_3plus': len(big), 'paragraphs_in_sections_3plus': sum(big)}


def run(root, membership, out) -> dict:
    t0 = time.time()
    out = Path(out)
    if out.exists():
        raise SystemExit(f'refusing: {out} exists')
    p = _paths(root)
    m_sha = ec.sha256(membership)
    v_meta = json.loads(Path(p['vectors_meta']).read_text(encoding='utf-8'))['vectors_sha256']
    v_sha = ec.sha256(p['vectors'])
    if m_sha != MEMBERSHIP_SHA or v_meta != VECTORS_SHA or v_sha != VECTORS_SHA:
        raise SystemExit(f'input hash differs: membership {m_sha}, vectors meta {v_meta}, vectors file {v_sha}')
    member = population(membership)
    got = derived_counts(member)
    if got != EXPECTED:
        raise SystemExit(f'population counts differ: {got} != {EXPECTED}')
    area, frame_rows = {}, 0
    for r in ec.read_jsonl(p['frame']):
        frame_rows += 1
        if r['sentence_id'] in member:
            if member[r['sentence_id']][0] != r['doc_id'] or area.setdefault(r['doc_id'], r['area']) != r['area']:
                raise SystemExit('frame and membership disagree on document or area')
    X = np.load(p['vectors'], mmap_mode='r')
    if len(X) != frame_rows:
        raise SystemExit('vectors and frame differ in rows')

    def docs_of(keep):
        for d, rows in _documents(p['frame']):
            if d not in keep:
                continue
            pop = [(i, r) for i, r in rows if r['sentence_id'] in member]
            yield {'doc': d, 'area': area[d], 'vecs': np.asarray(X[[i for i, _ in pop]], np.float32),
                   'para': [member[r['sentence_id']][2] for _, r in pop],
                   'sect': [member[r['sentence_id']][1] for _, r in pop],
                   'words': [len(tokens(r['text'])) for _, r in pop], 'ids': [r['sentence_id'] for _, r in pop]}

    boundary = boundary_check()
    res = analyse(sorted(area.items()), docs_of, keep_nearest=True)
    lv = res['levels']
    local = {t: lv[lvl]['local'][str(DECIDING_K)][t] for lvl in TARGETS for t in TARGETS[lvl]}
    confined = {t: lv[lvl]['confined'][str(DECIDING_K)][t] for lvl, t in EDGE_TARGET.items()}
    per_target = readings(local, confined, boundary['holds'])
    result = {
        'row': 'BU-01', 'built_by': 'machine-computed, no expert judgment; no provider call', 'label': LABEL,
        'reading': row_reading(per_target), 'per_target': per_target,
        'precedence': ('T1 and P1 read from local, a pass needing the confined variant to reproduce it'
                       if boundary['holds'] else 'boundary check does not hold for local: T1 and P1 read only '
                       'from the confined variant'),
        'boundary_check': boundary,
        'inputs_sha256': {'membership.jsonl': m_sha, 'vectors-sentence.npy': v_sha,
                          'frame.jsonl': ec.sha256(p['frame'])},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'population': {**got, 'frame_rows': frame_rows}, 'counts': res['counts'],
        'levels': lv,
        'settings': {'seed': SEED, 'restart_seeds': f'{SEED} + r, r < 10', 'shuffles': N_SHUFFLES,
                     'resamples': N_DRAWS, 'window': WINDOW, 'ks': list(KS), 'deciding_k': DECIDING_K,
                     'floor': FLOOR, 'interval_levels': [LEVEL_DECIDING, LEVEL_BESIDE], 'length_bins': BINS,
                     'length_edges': {lvl: res['fitted'][lvl]['edges'].tolist() for lvl in TARGETS}},
        'seconds': round(time.time() - t0, 1),
    }
    out.mkdir(parents=True)
    path = out / 'results.json'
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (out / 'results.json.sha256').write_text(f'{ec.sha256(path)}  results.json\n', encoding='utf-8')
    (out / 'nearest.private.json').write_text(json.dumps(res['nearest'], indent=1) + '\n', encoding='utf-8')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--root', required=True)
    r.add_argument('--membership', required=True)
    r.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    res = run(a.root, a.membership, a.out)
    print(json.dumps({'reading': res['reading'], 'per_target': res['per_target'],
                      'boundary_holds': res['boundary_check']['holds'], 'population': res['population'],
                      'seconds': res['seconds']}, indent=2))


if __name__ == '__main__':
    main()
