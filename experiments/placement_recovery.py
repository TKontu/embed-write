"""PL-01: own-paragraph recovery and the paragraph-position companion (D-043 item 2; no provider call).

Caller: its own command line; unwired by design (row OP-01 reads its output)::

    OMP_NUM_THREADS=2 python -m experiments.placement_recovery run --root ROOT --membership M --out OUT

``ROOT`` is the private output folder holding ``epistemic-corpus-v3`` and ``epistemic-dims`` (the loader of
``moves_inventory._paths``); ``M`` is MV-11's ``membership.jsonl``; ``OUT`` is private (``moves/pl01-r313``).

Criteria are frozen in row PL-01 of ``docs/todo-09-corpus.md`` (commit b2d1656). Choices this file makes where the
row is silent, fixed before the run:

* Population: frame sentences mapped by MV-11 to a paragraph with ``paragraph_size_frame >= 3`` (frame
  sentences of the paragraph; MV-12 renamed MV-11's ``paragraph_size``). Paragraphs are the
  population paragraphs of a document in source order; "previous and next" and "the same section" mean
  population paragraphs. A document with a single population paragraph has no neighbours and is skipped (counted).
* Score: cosine of the sentence to each candidate paragraph's centroid; the home centroid leaves the sentence out.
  A hit needs the home score strictly above every rival (a tie is a miss). Reading (a) is split into interior
  sentences (two neighbours, chance 1/3; the kill reads these) and first/last paragraphs (one neighbour, chance 1/2).
  Reading (b) uses sections with two or more population paragraphs.
* Arms: ``raw`` sentence vectors; ``centred`` with the mean of all frame sentences of the document removed; ``tfidf``
  over the same population paragraphs (lower-cased letter runs, raw term count times ``log(N / df) + 1``, ``df`` over
  population paragraphs; the sentence's own counts are removed from its home paragraph).
* Intervals: 95 % percentile intervals, 2000 resamples of documents, seed 313; the difference is paired.
* Companion: each population paragraph's third (mean frame ``pos`` of its sentences: first, middle, last) predicted
  from its mean raw vector by multinomial logistic regression (numpy, L2, standardised per fold), 5 folds split by
  document; accuracy pooled over folds.

Memory: the frame is streamed per document (two passes: document frequencies, then scoring); vectors are memory
mapped and only one document's rows are read at a time. Kept across documents: per-document hit counts and one mean
vector per population paragraph (a few thousand x 1024 float32). Machine-computed; no expert judgment.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments.membership import read_membership
from experiments.moves_inventory import _paths

MIN_SIZE = 3
DRAWS, SEED = 2000, 313
FOLDS = 5
KILL_TOP1, KILL_DIFF, KILL_COMPANION = 0.50, 0.05, 0.45
ARMS = ('raw', 'centred', 'tfidf')
READS = ('a_interior', 'a_first', 'a_last', 'a_all', 'b')
TOKEN = re.compile(r'[^\W\d_]+')


# --- scoring -------------------------------------------------------------------------------------------------------

def loo_centroids(X: np.ndarray) -> np.ndarray:
    """Centroid of each row's paragraph without the row itself."""
    return (X.sum(axis=0, keepdims=True) - X) / (len(X) - 1)


def _unit(A):
    n = np.linalg.norm(A, axis=-1, keepdims=True)
    return A / np.where(n == 0, 1, n)


def cosine_scorer(v: np.ndarray, C: np.ndarray) -> np.ndarray:
    return _unit(C) @ _unit(v[None, :])[0]


def top1_paragraph(paras: list, h: int, scorer=cosine_scorer, cands=None) -> np.ndarray:
    """Hit per sentence of paragraph ``h``: its home (leave-one-out) beats every candidate paragraph's centroid."""
    cands = [j for j in range(len(paras)) if j != h] if cands is None else cands
    home = loo_centroids(paras[h])
    rivals = np.stack([paras[j].mean(axis=0) for j in cands])
    out = np.zeros(len(paras[h]), bool)
    for i, v in enumerate(paras[h]):
        s_home = float(scorer(v, home[i][None, :])[0])
        out[i] = s_home > float(scorer(v, rivals).max())
    return out


def neighbours(i: int, n: int) -> list:
    return [j for j in (i - 1, i + 1) if 0 <= j < n]


def edge_kind(i: int, n: int) -> str:
    return 'first' if i == 0 else 'last' if i == n - 1 else 'interior'


def section_set(i: int, sections: list) -> list:
    return [j for j, s in enumerate(sections) if s == sections[i] and j != i]


def tokens(text: str) -> list:
    return TOKEN.findall(text.lower())


def _tfidf(counts: Counter, idf: dict) -> dict:
    return {t: c * idf.get(t, 0.0) for t, c in counts.items() if c > 0}


def _cos(a: dict, b: dict) -> float:
    na, nb = math.sqrt(sum(x * x for x in a.values())), math.sqrt(sum(x * x for x in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items()) / (na * nb)


def tfidf_top1(paras: list, h: int, idf: dict, cands=None, totals=None) -> np.ndarray:
    """Same as ``top1_paragraph`` on TF-IDF: ``paras`` holds token lists per sentence per paragraph."""
    cands = [j for j in range(len(paras)) if j != h] if cands is None else cands
    totals = totals or [Counter(t for s in p for t in s) for p in paras]
    rivals = [_tfidf(totals[j], idf) for j in cands]
    out = np.zeros(len(paras[h]), bool)
    for i, sent in enumerate(paras[h]):
        sc = Counter(sent)
        v = _tfidf(sc, idf)
        home = _tfidf(totals[h] - sc, idf)
        s_home = _cos(v, home)
        out[i] = s_home > max(_cos(v, r) for r in rivals)
    return out


# --- companion -----------------------------------------------------------------------------------------------------

def third(pos: float) -> int:
    return min(int(pos * 3), 2)


def document_folds(doc: np.ndarray, k: int = FOLDS, seed: int = SEED) -> np.ndarray:
    names = np.unique(doc)
    np.random.default_rng(seed).shuffle(names)
    fold_of = {d: i % k for i, d in enumerate(names)}
    return np.array([fold_of[d] for d in doc])


def _fit_softmax(X, y, classes=3, l2=1e-2, iters=400, lr=0.5):
    W, b = np.zeros((X.shape[1], classes)), np.zeros(classes)
    Y = np.eye(classes)[y]
    for _ in range(iters):
        Z = X @ W + b
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / len(X)
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b


def cross_predict(X, y, doc, k: int = FOLDS, seed: int = SEED) -> np.ndarray:
    folds = document_folds(doc, k, seed)
    pred = np.empty(len(y), int)
    for f in range(k):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        W, b = _fit_softmax((X[tr] - mu) / sd, y[tr])
        pred[te] = np.argmax(((X[te] - mu) / sd) @ W + b, axis=1)
    return pred


# --- intervals and reading -----------------------------------------------------------------------------------------

def _draws(n_docs, draws, seed):
    return np.random.default_rng(seed).integers(0, n_docs, (draws, n_docs))


def boot_share(hits, n, draws: int = DRAWS, seed: int = SEED) -> tuple:
    hits, n = np.asarray(hits, float), np.asarray(n, float)
    idx = _draws(len(n), draws, seed)
    den = n[idx].sum(axis=1)
    s = hits[idx].sum(axis=1) / np.where(den == 0, 1, den)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def boot_diff(a, b, n, draws: int = DRAWS, seed: int = SEED) -> tuple:
    a, b, n = (np.asarray(x, float) for x in (a, b, n))
    idx = _draws(len(n), draws, seed)
    den = n[idx].sum(axis=1)
    s = (a[idx].sum(axis=1) - b[idx].sum(axis=1)) / np.where(den == 0, 1, den)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def reading(top1_best: float, diff_ci: tuple, diff_point: float) -> str:
    killed = top1_best < KILL_TOP1 or diff_point < KILL_DIFF or diff_ci[0] <= 0
    return 'no placement signal' if killed else 'placement signal'


# --- run -----------------------------------------------------------------------------------------------------------

def _membership(path, report=None) -> dict:
    """Population membership; ``report`` (a dict) receives the rows read and the unmapped rows by reason (MV-12)."""
    keep, m = {}, read_membership(path)
    for r in m:
        if r['paragraph_size_frame'] >= MIN_SIZE:
            keep[r['sentence_id']] = (r['section_key'], r['paragraph'])
    if report is not None:
        report.update(rows=m.rows, unmapped=dict(m.unmapped), unmapped_total=sum(m.unmapped.values()))
    return keep


def _documents(frame):
    """Yields (doc_id, [(row, record)]) per document; the frame is grouped by document."""
    cur, rows = None, []
    for i, r in enumerate(ec.read_jsonl(frame)):
        if r['doc_id'] != cur and rows:
            yield cur, rows
            rows = []
        cur = r['doc_id']
        rows.append((i, r))
    if rows:
        yield cur, rows


def _paragraphs(rows, member):
    groups = defaultdict(list)
    for i, r in rows:
        if r['sentence_id'] in member:
            groups[member[r['sentence_id']]].append((i, r))
    keys = sorted(groups, key=lambda k: k[1])
    return keys, [groups[k] for k in keys]


def run(root, membership, out) -> dict:
    t0 = time.time()
    p = _paths(root)
    membership_report = {}
    member = _membership(membership, membership_report)
    X = np.load(p['vectors'], mmap_mode='r')
    # pass 1: document frequencies over population paragraphs
    df, n_par = Counter(), 0
    for _, rows in _documents(p['frame']):
        _, groups = _paragraphs(rows, member)
        for g in groups:
            df.update({t for _, r in g for t in tokens(r['text'])})
            n_par += 1
    idf = {t: math.log(n_par / c) + 1 for t, c in df.items()}
    # pass 2: scoring per document
    docs, skipped = [], 0
    hits = {a: {r: [] for r in READS} for a in ARMS}
    tot = {r: [] for r in READS}
    chance = defaultdict(float)
    comp_X, comp_y, comp_doc = [], [], []
    rows_seen = 0
    for d, rows in _documents(p['frame']):
        rows_seen += len(rows)
        keys, groups = _paragraphs(rows, member)
        if len(groups) < 2:
            skipped += 1
            continue
        docs.append(d)
        dX = np.asarray(X[rows[0][0]:rows[-1][0] + 1], dtype=np.float64)
        mean = dX.mean(axis=0)
        base = rows[0][0]
        vec = {'raw': [dX[[i - base for i, _ in g]] for g in groups]}
        vec['centred'] = [v - mean for v in vec['raw']]
        toks = [[tokens(r['text']) for _, r in g] for g in groups]
        totals = [Counter(t for s in pp for t in s) for pp in toks]
        sections = [k[0] for k in keys]
        n = len(groups)
        h_doc = {a: dict.fromkeys(READS, 0) for a in ARMS}
        t_doc = dict.fromkeys(READS, 0)
        for h in range(n):
            kind = edge_kind(h, n)
            m = len(groups[h])
            nb, ss = neighbours(h, n), section_set(h, sections)
            res = {a: {'a': top1_paragraph(vec[a], h, cands=nb)} for a in ('raw', 'centred')}
            res['tfidf'] = {'a': tfidf_top1(toks, h, idf, cands=nb, totals=totals)}
            if ss:
                for a in ('raw', 'centred'):
                    res[a]['b'] = top1_paragraph(vec[a], h, cands=ss)
                res['tfidf']['b'] = tfidf_top1(toks, h, idf, cands=ss, totals=totals)
                t_doc['b'] += m
                chance['b'] += m / (len(ss) + 1)
            ra = f'a_{kind}'
            t_doc[ra] += m
            t_doc['a_all'] += m
            chance[ra] += m / (len(nb) + 1)
            chance['a_all'] += m / (len(nb) + 1)
            for a in ARMS:
                k = int(res[a]['a'].sum())
                h_doc[a][ra] += k
                h_doc[a]['a_all'] += k
                if ss:
                    h_doc[a]['b'] += int(res[a]['b'].sum())
            comp_X.append(vec['raw'][h].mean(axis=0).astype(np.float32))
            comp_y.append(third(float(np.mean([float(r['pos']) for _, r in groups[h]]))))
            comp_doc.append(len(docs) - 1)
        for r in READS:
            tot[r].append(t_doc[r])
            for a in ARMS:
                hits[a][r].append(h_doc[a][r])
    readings = {}
    for r in READS:
        nn = np.array(tot[r])
        readings[r] = {'sentences': int(nn.sum()), 'chance': chance[r] / max(nn.sum(), 1), 'arms': {}}
        for a in ARMS:
            hh = np.array(hits[a][r])
            lo, hi = boot_share(hh, nn)
            readings[r]['arms'][a] = {'top1': float(hh.sum() / max(nn.sum(), 1)), 'ci95': [lo, hi]}
    best = max(('raw', 'centred'), key=lambda a: readings['a_interior']['arms'][a]['top1'])
    diffs = {}
    for r in READS:
        nn = np.array(tot[r])
        dp = readings[r]['arms'][best]['top1'] - readings[r]['arms']['tfidf']['top1']
        diffs[r] = {'point': dp, 'ci95': list(boot_diff(hits[best][r], hits['tfidf'][r], nn))}
    cX, cy, cd = np.stack(comp_X), np.array(comp_y), np.array(comp_doc)
    pred = cross_predict(cX.astype(np.float64), cy, cd)
    fold_acc = [(pred[document_folds(cd) == f] == cy[document_folds(cd) == f]).mean() for f in range(FOLDS)]
    acc = float((pred == cy).mean())
    by_doc = np.bincount(cd, weights=(pred == cy).astype(float)), np.bincount(cd)
    companion = {'paragraphs': int(len(cy)), 'accuracy': acc, 'ci95': list(boot_share(*by_doc)),
                 'fold_accuracy': [float(x) for x in fold_acc],
                 'class_share': [float((cy == c).mean()) for c in range(3)],
                 'majority': float(np.bincount(cy).max() / len(cy)),
                 'reading': 'killed (under 45 %)' if acc < KILL_COMPANION else 'not killed'}
    main = readings['a_interior']['arms'][best]['top1']
    result = {
        'row': 'PL-01', 'decision': 'D-043', 'frozen_commit': 'b2d1656', 'built_by': 'machine-computed, no expert judgment',
        'inputs_sha256': {'membership.jsonl': ec.sha256(membership), 'frame.jsonl': ec.sha256(p['frame']),
                          'vectors-sentence.npy': ec.sha256(p['vectors'])},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'population': {'frame_sentences': rows_seen, 'population_sentences': len(member),
                       'population_paragraphs': n_par, 'documents_scored': len(docs),
                       'documents_skipped_single_paragraph': skipped, 'membership': membership_report},
        'readings': readings, 'best_vector_arm': best, 'difference_over_tfidf': diffs, 'companion': companion,
        'kill': {'top1_a_interior_best': main, 'difference': diffs['a_interior']},
        'reading': reading(main, tuple(diffs['a_interior']['ci95']), diffs['a_interior']['point']),
        'settings': {'min_size': MIN_SIZE, 'draws': DRAWS, 'seed': SEED, 'folds': FOLDS},
        'seconds': round(time.time() - t0, 1),
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'results.json'
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (out / 'results.json.sha256').write_text(f'{ec.sha256(path)}  results.json\n', encoding='utf-8')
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
    print(json.dumps({'reading': res['reading'], 'kill': res['kill'], 'companion': res['companion']['accuracy'],
                      'population': res['population']}, indent=2))


if __name__ == '__main__':
    main()
