"""PL-05: a document-wide placement reading, and whether it names a far plant's home (D-049 item 3; no provider call).

Caller: its own command line; unwired by design (the reading against OP-01's marks wires the placement modules)::

    OMP_NUM_THREADS=2 python -m experiments.placement_wide run --root ROOT --membership M --out OUT

``ROOT``, ``M`` as PL-01..PL-04; ``OUT`` is private (``moves/pl05-r313``). PL-03's candidates are read from
``OUT/../pl03-r313/candidates.jsonl`` unless ``--pl03`` names them.

Criteria are frozen in row PL-05 of ``docs/todo-09-corpus.md`` (PR #990). Population, structure pass, records, draws
and donor material are ``experiments.placement_far``'s; AUC, resampled AUC and intervals
``experiments.placement_candidates``'s; ``boot_metric`` and ``resample_index`` ``experiments.planted_misplacement``'s;
all reused unchanged. Choices this file makes where the row is silent, fixed before the run:

* Draws: ``pf.draw_all(structure, 1)``: near draw k = 0 (PL-02's), far and foreign with PL-04's seeds; generators are
  separate, so drawing one near draw instead of 20 changes no far or foreign draw.
* Scores per arm from one score vector per sentence: score(x, p) for every population paragraph p of the document
  (centred: ``pl.cosine_scorer`` against the paragraph centroids; TF-IDF: ``pl._cos`` against the paragraph's
  token-total TF-IDF vector), own(x) against q without x; N = best neighbour - own, W = best of every p != q - own,
  O = -own. N and W come from the same vector, so W >= N exactly. N is recomputed here, not taken from
  ``pc.misfit_vec`` (equal to rounding; the run's re-derivation stop guards the figures).
* Paragraph centroids / TF-IDF vectors are computed once per document; a plant replaces only the rival it alters
  (near: the home without s, as PL-02's altered document; far: the home without the copied s; foreign: none). Own of a
  plant is q as it was (the plant left out), as PL-02's leave-one-out.
* PL-02's verdict for near plants (the plant is q's top misfit) is taken from ``pc.misfit_vec`` on the altered
  document, centred arm only; it gives PL-03's threshold (median centred N of hit plants, unrounded; the run checks it
  rounds to 0.248831) and is reported only as that threshold's basis.
* Naming (near, far): rivals = every population paragraph other than q (near: the altered document, its home without
  s); hit = the home's score strictly above every other rival; tie = the home equal to the best other rival (no hit,
  counted); chance = 1 / rivals. Top 3: hit when fewer than four rivals, or the home strictly above the third-best
  other rival (the fourth-best rival when the home is in the top 3); chance min(3, rivals) / rivals (approximate under
  ties). Near among q's two neighbours: hit = home strictly above q's other neighbour, tie counted, chance 1/2; a q
  with one neighbour (the home) is a hit with chance 1 and is counted.
* (hits - chances) / plants per kind and arm: ``pm.boot_metric`` over per-document sums of the 65 documents (a
  document with no plant contributes zeros), 2,000 resamples, seed 20261209; dropped resamples (no plant drawn) are
  counted here on the same ``pm.resample_index``. AUC intervals use the same resample matrix; W - N paired
  differences and centred - TF-IDF differences are taken per resample on it.
* Thresholds: per score and arm the 938th largest native value; ``at_or_above`` and ``tied_at_threshold`` reported.
  For N the shares use PL-03's threshold (above); N's 938th largest value is reported beside it.
* Natives whose best other paragraph is not a neighbour: the best non-neighbour score strictly above the best
  neighbour score (a tie counts as neighbour).
* Per-document centred W AUC for far plants: a document's far plants against that document's natives, point only;
  median over documents with at least one far plant.
* Eligibility as PL-04 (near by home, far and foreign by q; natives from eligible hosts); detection and naming.
* Distance bands as PL-04 (population positions: 2, 3-5, 6+): far count, W sentence AUC (point) and naming per arm.
* Candidates: natives with centred W at or above W's 938th largest centred native value, written privately with
  sentence id, doc index, W, N and the best paragraph's (section key, paragraph). Overlap with PL-03's file by id.

Memory: one document at a time; held across documents scalar scores, document indices, native sentence ids and best
paragraph keys (for the candidate list) and PL-04's foreign donor material. Machine-computed; no expert judgment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import placement_candidates as pc
from experiments import placement_far as pf
from experiments import placement_recovery as pl
from experiments import planted_misplacement as pm
from experiments.moves_inventory import _paths

ARMS = pc.ARMS
SCORES = ('N', 'W', 'O')
KINDS = ('near', 'far', 'foreign')
DOCUMENTS = 65
TOP_COUNT = 938
FAR_FLOOR = NEAR_FLOOR = 0.75
HIT_FLOOR = 0.25
EXPECT_N = {'near': 0.8369, 'far': 0.7282, 'foreign': 0.7288}
EXPECT_COUNTS = {'near': 6008, 'far': 6007, 'far_skipped': 1, 'foreign': 6008}
EXPECT_SHARES = {'near': 0.3331, 'far': 0.0478, 'foreign': 0.0283}
EXPECT_THRESHOLD = 0.248831
LABEL = 'machine-planted calibration; real misplacements not measured'
LIMITS = ['planted, not real', 'far plants are copies and differ in topic more than a real misplacement may',
          'the source is assumed mostly well placed', 'one draw', 'a candidate is not shown to be misplaced',
          "W's rivals grow with the document's length, so pooled W is not like for like across documents"]
WORDS = {'a': 'does not find far plants better', 'b': 'does not name the home', 'c': 'costs the neighbour case'}


# --- scores --------------------------------------------------------------------------------------------------------

def reps(paras, arm, idf):
    """Rival representation of every paragraph: centroid rows (centred) or TF-IDF vectors of token totals."""
    if arm == 'centred':
        return np.stack([p.mean(axis=0) for p in paras])
    return [pl._tfidf(Counter(t for s in p for t in s), idf) for p in paras]


def without(para, s, arm, idf):
    """Representation of a paragraph with sentence ``s`` left out."""
    if arm == 'centred':
        return np.delete(para, s, axis=0).mean(axis=0)
    return pl._tfidf(Counter(t for j, sent in enumerate(para) if j != s for t in sent), idf)


def score_all(x, R, arm, idf) -> np.ndarray:
    if arm == 'centred':
        return pl.cosine_scorer(x, R)
    v = pl._tfidf(Counter(x), idf)
    return np.array([pl._cos(v, r) for r in R])


def score_one(x, rep, arm, idf) -> float:
    if arm == 'centred':
        return float(pl.cosine_scorer(x, rep[None, :])[0])
    return pl._cos(pl._tfidf(Counter(x), idf), rep)


def read(sc, own, q):
    """N, W, O and the best other paragraph from one score vector ``sc`` over every paragraph (q's entry ignored)."""
    n = len(sc)
    nb = pl.neighbours(q, n)
    others = [p for p in range(n) if p != q]
    bn = float(max(sc[j] for j in nb))
    vals = sc[others]
    b = int(np.argmax(vals))
    bw = float(vals[b])
    far = [p for p in others if p not in nb]
    nonnb = bool(far) and float(max(sc[p] for p in far)) > bn
    return {'N': bn - own, 'W': bw - own, 'O': -own, 'best': others[b], 'nonnb': nonnb}


def _swap(R, j, rep):
    if isinstance(R, np.ndarray):
        R = R.copy()
    else:
        R = list(R)
    R[j] = rep
    return R


def plant_scores(rec, arm, idf, q, x, drop=None, R=None):
    """Scores of a plant x appended to q. ``drop=(h, s)``: paragraph h is scored without its sentence s."""
    paras = rec[arm]
    R = reps(paras, arm, idf) if R is None else R
    own_rep = R[q]                       # q as it was: the plant left out
    if drop is not None:
        h, s = drop
        R = _swap(R, h, without(paras[h], s, arm, idf))
    sc = score_all(x, R, arm, idf)
    out = read(sc, score_one(x, own_rep, arm, idf), q)
    out['scores'] = sc
    return out


# --- naming --------------------------------------------------------------------------------------------------------

def name(sc, q, home) -> dict:
    others = [float(sc[p]) for p in range(len(sc)) if p not in (q, home)]
    rivals = len(others) + 1
    hs = float(sc[home])
    top = max(others) if others else -np.inf
    srt = sorted(others, reverse=True)
    return {'hit': hs > top, 'tie': hs == top, 'rivals': rivals, 'chance': 1.0 / rivals,
            'top3': rivals < 4 or hs > srt[2], 'chance3': min(3, rivals) / rivals}


def name_two(sc, q, home) -> dict:
    other = [j for j in pl.neighbours(q, len(sc)) if j != home]
    if not other:
        return {'hit': True, 'tie': False, 'chance': 1.0, 'one_neighbour': True}
    o = float(sc[other[0]])
    hs = float(sc[home])
    return {'hit': hs > o, 'tie': hs == o, 'chance': 0.5, 'one_neighbour': False}


# --- evaluation ----------------------------------------------------------------------------------------------------

def _kind_unit():
    u = {'dp': [], 'elig': [], 'dist': [], 'chance': [], 'chance3': [], 'rivals': [],
         'two_chance': [], 'one_neighbour': 0, 'pl02_hit': []}
    for a in ARMS:
        u[a] = {s: [] for s in SCORES} | {'hit': [], 'tie': [], 'top3': [], 'two_hit': [], 'two_tie': []}
    return u


def evaluate(docs, draws, donors, idf, kinds=KINDS, drop_home=True) -> dict:
    """Score natives and plants one document at a time; returns scalars (plus native ids and best keys)."""
    u = {'nat': {a: {s: [] for s in SCORES} | {'nonnb': []} for a in ARMS}, 'dn': [], 'elig_n': [],
         'cand': [], 'far_skipped': 0}
    for kind in KINDS:
        u[kind] = _kind_unit()
    for k, rec in enumerate(docs):
        n = len(rec['centred'])
        hs = pm.hosts(n)
        R = {a: reps(rec[a], a, idf) for a in ARMS}
        sids, keys = rec.get('sids'), rec.get('keys')
        for q in hs:
            per = {}
            for a in ARMS:
                paras = rec[a]
                loo = pl.loo_centroids(paras[q]) if a == 'centred' else None
                rows = []
                for i, x in enumerate(paras[q]):
                    own_rep = loo[i] if a == 'centred' else without(paras[q], i, a, idf)
                    r = read(score_all(x, R[a], a, idf), score_one(x, own_rep, a, idf), q)
                    for s in SCORES:
                        u['nat'][a][s].append(r[s])
                    u['nat'][a]['nonnb'].append(r['nonnb'])
                    rows.append(r)
                per[a] = rows
            m = len(rec['centred'][q])
            u['dn'].extend([k] * m)
            u['elig_n'].extend([bool(rec['eligible'][q])] * m)
            for i, r in enumerate(per['centred']):
                u['cand'].append((k, sids[q][i] if sids else None, r['W'], r['N'],
                                  list(keys[r['best']]) if keys else r['best']))
        if 'near' in kinds:
            unit = u['near']
            for h, (s, qd) in zip(hs, draws['near'][0][k]):
                q = h - 1 if qd == 0 else h + 1
                unit['dp'].append(k)
                unit['elig'].append(bool(rec['eligible'][h]))
                unit['rivals'].append(n - 1)
                for a in ARMS:
                    r = plant_scores(rec, a, idf, q, rec[a][h][s], drop=(h, s), R=R[a])
                    _add_named(unit, a, r, q, h, two=True)
                alt, q2 = pm.plant(rec['centred'], h, s, qd)
                mis, best = pc.misfit_vec(alt, q2)
                unit['pl02_hit'].append(pc.verdict(mis, best[-1])['hit'])
        if 'far' in kinds:
            unit = u['far']
            for q, item in zip(hs, draws['far'][k]):
                if item is None:
                    u['far_skipped'] += 1
                    continue
                h, s = item
                unit['dp'].append(k)
                unit['elig'].append(bool(rec['eligible'][q]))
                unit['dist'].append(abs(h - q))
                unit['rivals'].append(n - 1)
                for a in ARMS:
                    r = plant_scores(rec, a, idf, q, rec[a][h][s], drop=(h, s) if drop_home else None, R=R[a])
                    _add_named(unit, a, r, q, h, two=False)
        if 'foreign' in kinds:
            unit = u['foreign']
            for q, key in zip(hs, draws['foreign'][k]):
                unit['dp'].append(k)
                unit['elig'].append(bool(rec['eligible'][q]))
                for a in ARMS:
                    r = plant_scores(rec, a, idf, q, pf.foreign_item(donors[key], rec, a), R=R[a])
                    for sname in SCORES:
                        unit[a][sname].append(r[sname])
    return u


def _add_named(unit, a, r, q, h, two):
    for s in SCORES:
        unit[a][s].append(r[s])
    nm = name(r['scores'], q, h)
    unit[a]['hit'].append(nm['hit'])
    unit[a]['tie'].append(nm['tie'])
    unit[a]['top3'].append(nm['top3'])
    if a == 'centred':
        unit['chance'].append(nm['chance'])
        unit['chance3'].append(nm['chance3'])
    if two:
        t = name_two(r['scores'], q, h)
        unit[a]['two_hit'].append(t['hit'])
        unit[a]['two_tie'].append(t['tie'])
        if a == 'centred':
            unit['two_chance'].append(t['chance'])
            unit['one_neighbour'] += t['one_neighbour']


# --- figures -------------------------------------------------------------------------------------------------------

def count_threshold(values, k: int = TOP_COUNT) -> dict:
    v = np.asarray(values, float)
    thr = float(np.sort(v)[::-1][k - 1])
    return {'threshold': thr, 'at_or_above': int((v >= thr).sum()), 'tied_at_threshold': int((v == thr).sum())}


def _auc(pos, dpos, neg, dneg, idx):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None, None
    point, ties = pc.auc(pos, neg)
    f = pc.boot_auc(pos, dpos, neg, dneg, idx)
    return {'auc': point, 'ci95': list(pc.ci(f)), 'tied_pairs': ties, 'positives': int(len(pos)),
            'negatives': int(len(neg)), 'resamples_dropped': int(np.isnan(f).sum())}, f


def _diff(a, fa, b, fb):
    return {'point': a['auc'] - b['auc'], 'ci95': list(pc.ci(fa - fb))}


def naming_block(hits, chances, dp, n_docs, idx, draws, ties=None) -> dict:
    hits, chances, dp = np.asarray(hits, float), np.asarray(chances, float), np.asarray(dp, int)
    if not len(hits):
        return None
    h = np.bincount(dp, weights=hits, minlength=n_docs)
    c = np.bincount(dp, weights=chances, minlength=n_docs)
    n = np.bincount(dp, minlength=n_docs).astype(float)
    point, lohi = pm.boot_metric(h, c, n, draws, pc.RESAMPLE_SEED)
    out = {'plants': int(len(hits)), 'hits': int(hits.sum()), 'hit_rate': float(hits.mean()),
           'mean_chance': float(chances.mean()), 'excess': {'point': point, 'ci95': list(lohi)},
           'resamples_dropped': int((n[idx].sum(axis=1) == 0).sum())}
    if ties is not None:
        out['ties'] = int(np.sum(ties))
    return out


def reading(far_w, far_diff, far_hit, far_excess, near_w) -> dict:
    (wp, _), (_dp, (dlo, _dhi)), (_ep, (elo, _ehi)) = far_w, far_diff, far_excess
    killed = []
    if wp < FAR_FLOOR or dlo <= 0:
        killed.append('a')
    if far_hit < HIT_FLOOR or elo <= 0:
        killed.append('b')
    if near_w < NEAR_FLOOR:
        killed.append('c')
    out = {'killed': killed, 'label': LABEL, 'named': [], 'beside': []}
    if not killed:
        out['reading'] = 'document-wide placement holds'
    elif 'a' in killed and 'b' in killed:
        out['reading'] = 'document-wide reading does not help'
        out['beside'] = [WORDS['c']] if 'c' in killed else []
    else:
        out['reading'] = 'document-wide placement holds in part'
        out['named'] = [WORDS[x] for x in killed]
    return out


def check_rederived(n_aucs: dict, counts: dict, shares: dict, threshold: float):
    got = {k: round(v, 4) for k, v in n_aucs.items()}
    if got != EXPECT_N:
        raise SystemExit(f'PL-04 N sentence AUCs differ: {got} != {EXPECT_N}')
    if counts != EXPECT_COUNTS:
        raise SystemExit(f'PL-04 plant counts differ: {counts} != {EXPECT_COUNTS}')
    got = {k: round(v, 4) for k, v in shares.items()}
    if got != EXPECT_SHARES:
        raise SystemExit(f'PL-04 shares differ: {got} != {EXPECT_SHARES}')
    if round(threshold, 6) != EXPECT_THRESHOLD:
        raise SystemExit(f'PL-03 threshold differs: {threshold} != {EXPECT_THRESHOLD}')


def _src(u, kind):
    return u[kind]


def summarise(u: dict, n_docs: int, draws: int = pc.DRAWS, check: bool = True) -> dict:
    idx = pm.resample_index(n_docs, draws, pc.RESAMPLE_SEED)
    dn = np.array(u['dn'], int)
    en = np.array(u['elig_n'], bool)
    nat = {a: {s: np.array(u['nat'][a][s]) for s in SCORES} for a in ARMS}
    det, boots = {}, {}
    for kind in KINDS:
        src = u[kind]
        dp = np.array(src['dp'], int)
        ep = np.array(src['elig'], bool)
        det[kind] = {}
        for s in SCORES:
            det[kind][s] = {'all': {}, 'eligible': {}}
            for a in ARMS:
                pos = np.array(src[a][s])
                res, f = _auc(pos, dp, nat[a][s], dn, idx)
                det[kind][s]['all'][a] = res
                boots[(kind, s, a)] = f
                if ep.any() and en.any():
                    det[kind][s]['eligible'][a], _ = _auc(pos[ep], dp[ep], nat[a][s][en], dn[en], idx)
            if boots[(kind, s, 'centred')] is not None:
                det[kind][s]['all']['centred_minus_tfidf'] = _diff(
                    det[kind][s]['all']['centred'], boots[(kind, s, 'centred')],
                    det[kind][s]['all']['tfidf'], boots[(kind, s, 'tfidf')])
        for a in ARMS:
            if boots[(kind, 'W', a)] is not None:
                det[kind]['W_minus_N_' + a] = _diff(det[kind]['W']['all'][a], boots[(kind, 'W', a)],
                                                    det[kind]['N']['all'][a], boots[(kind, 'N', a)])
    naming = {}
    for kind in ('near', 'far'):
        src = u[kind]
        ep = np.array(src['elig'], bool)
        naming[kind] = {'all': {}, 'eligible': {}, 'top3': {}}
        for a in ARMS:
            naming[kind]['all'][a] = naming_block(src[a]['hit'], src['chance'], src['dp'], n_docs, idx, draws,
                                                  src[a]['tie'])
            if ep.any():
                naming[kind]['eligible'][a] = naming_block(np.array(src[a]['hit'])[ep], np.array(src['chance'])[ep],
                                                           np.array(src['dp'])[ep], n_docs, idx, draws)
            naming[kind]['top3'][a] = naming_block(src[a]['top3'], src['chance3'], src['dp'], n_docs, idx, draws)
        if kind == 'near':
            naming[kind]['two_neighbours'] = {
                a: naming_block(src[a]['two_hit'], src['two_chance'], src['dp'], n_docs, idx, draws,
                                src[a]['two_tie']) for a in ARMS}
            naming[kind]['two_neighbours']['one_neighbour_plants'] = int(src['one_neighbour'])
    # thresholds
    near = u['near']
    sp_n = np.array(near['centred']['N'])
    hit02 = np.array(near['pl02_hit'], bool)
    thr0 = float(np.median(sp_n[hit02])) if hit02.any() else float('nan')
    thresholds = {}
    for a in ARMS:
        thresholds[a] = {}
        for s in SCORES:
            t = count_threshold(nat[a][s]) if len(nat[a][s]) >= TOP_COUNT else None
            row = {'count_threshold': t}
            use = thr0 if (s == 'N' and a == 'centred') else (t['threshold'] if t else None)
            row['threshold_used'] = use
            if use is not None:
                row['natives_at_or_above_used'] = int((nat[a][s] >= use).sum())
                row['shares'] = {kind: (float((np.array(u[kind][a][s]) >= use).mean()) if u[kind]['dp'] else None)
                                 for kind in KINDS}
            thresholds[a][s] = row
    # distance bands
    far = u['far']
    bands = {}
    for b in ('2', '3-5', '6+'):
        sel = np.array([pf.band(d) == b for d in far['dist']], bool)
        row = {'plants': int(sel.sum())}
        for a in ARMS:
            w = np.array(far[a]['W'])[sel]
            row[a] = {'W_sentence_auc': pc.auc(w, nat[a]['W'])[0] if sel.any() else None,
                      'naming': naming_block(np.array(far[a]['hit'])[sel], np.array(far['chance'])[sel],
                                             np.array(far['dp'])[sel], n_docs, idx, draws) if sel.any() else None}
        bands[b] = row
    # per-document far W AUC
    fdp = np.array(far['dp'], int)
    fw = np.array(far['centred']['W'])
    per_doc = [pc.auc(fw[fdp == k], nat['centred']['W'][dn == k])[0] for k in range(n_docs)
               if (fdp == k).any() and (dn == k).any()]
    out = {
        'detection': det, 'naming': naming, 'thresholds': thresholds, 'pl03_threshold': thr0,
        'far_by_distance': bands, 'far_skipped_hosts': u['far_skipped'],
        'counts': {kind: len(u[kind]['dp']) for kind in KINDS},
        'natives': int(len(dn)), 'eligible_natives': int(en.sum()),
        'natives_best_not_neighbour': {a: float(np.mean(u['nat'][a]['nonnb'])) for a in ARMS},
        'far_W_auc_per_document': {'median': float(np.median(per_doc)) if per_doc else None,
                                   'documents': len(per_doc), 'left_out': n_docs - len(per_doc)},
        'near_pl02_hits': int(hit02.sum()),
    }
    if check:
        check_rederived({kind: det[kind]['N']['all']['centred']['auc'] for kind in KINDS},
                        {'near': out['counts']['near'], 'far': out['counts']['far'],
                         'far_skipped': u['far_skipped'], 'foreign': out['counts']['foreign']},
                        thresholds['centred']['N']['shares'], thr0)
    return out


# --- run -----------------------------------------------------------------------------------------------------------

def _records(p, member, X, doc_ids, eligible):
    """``pf._records`` plus sentence ids and paragraph keys (same records, same document mean)."""
    want = set(doc_ids)
    for d, rows in pl._documents(p['frame']):
        if d not in want:
            continue
        keys, groups = pl._paragraphs(rows, member)
        dX = np.asarray(X[rows[0][0]:rows[-1][0] + 1], dtype=np.float64)
        base = rows[0][0]
        raw = [dX[[i - base for i, _ in g]] for g in groups]
        flags_out = [None] * len(groups)
        flags = eligible(d)
        for h in pm.hosts(len(groups)):
            para_no = keys[h][1]
            if para_no >= len(flags):
                raise SystemExit(f'eligibility: paragraph {para_no} beyond the source ({len(flags)})')
            flags_out[h] = bool(flags[para_no])
        rec = pf.doc_record(raw, [[pl.tokens(r['text']) for _, r in g] for g in groups], flags_out)
        rec['mean'] = dX.mean(axis=0)              # all frame sentences of the document, as PL-02..PL-04
        rec['centred'] = [v - rec['mean'] for v in raw]
        rec['sids'] = [[r['sentence_id'] for _, r in g] for g in groups]
        rec['keys'] = keys
        yield rec


def run(root, membership, out, pl03=None, eligible=pm._eligible) -> dict:
    t0 = time.time()
    p = _paths(root)
    out = Path(out)
    pl03 = Path(pl03) if pl03 else out.parent / 'pl03-r313' / 'candidates.jsonl'
    pl03_ids = {json.loads(line)['sentence_id'] for line in pl03.read_text(encoding='utf-8').splitlines() if line}
    if len(pl03_ids) != pf.EXPECT_CANDIDATES:
        raise SystemExit(f'PL-03 candidates: {len(pl03_ids)} != {pf.EXPECT_CANDIDATES}')
    member = pl._membership(membership)
    X = np.load(p['vectors'], mmap_mode='r')
    idf, got, structure, doc_ids = pf._structure_pass(p, member)
    if got != pm.EXPECT:
        raise SystemExit(f'population differs from PL-01: {got} != {pm.EXPECT}')
    if len(doc_ids) != DOCUMENTS:
        raise SystemExit(f'population documents with hosts: {len(doc_ids)} != {DOCUMENTS}')
    draws = pf.draw_all(structure, 1)
    donors = pf.donor_material(pf._records(p, member, X, doc_ids, None), draws['foreign'])
    u = evaluate(_records(p, member, X, doc_ids, eligible), draws, donors, idf)
    figs = summarise(u, len(doc_ids))
    det, nm = figs['detection'], figs['naming']
    fw, nw = det['far']['W']['all']['centred'], det['near']['W']['all']['centred']
    fd = det['far']['W_minus_N_centred']
    fn = nm['far']['all']['centred']
    read_ = reading((fw['auc'], tuple(fw['ci95'])), (fd['point'], tuple(fd['ci95'])), fn['hit_rate'],
                    (fn['excess']['point'], tuple(fn['excess']['ci95'])), nw['auc'])
    wthr = figs['thresholds']['centred']['W']['count_threshold']['threshold']
    out.mkdir(parents=True, exist_ok=True)
    n_cand = overlap = 0
    with (out / 'candidates.jsonl').open('w', encoding='utf-8') as fh:
        for k, sid, w, n_, best in u['cand']:
            if w >= wthr:
                n_cand += 1
                overlap += sid in pl03_ids
                fh.write(json.dumps({'sentence_id': sid, 'doc_index': k, 'W': w, 'N': n_, 'best': best}) + '\n')
    figs['candidates'] = {'W_threshold': wthr, 'candidates': n_cand, 'among_pl03_candidates': overlap,
                          'pl03_candidates': len(pl03_ids)}
    result = {
        'row': 'PL-05', 'decision': 'D-049 item 3', 'frozen': 'PR #990',
        'built_by': 'machine-computed, no expert judgment',
        'inputs_sha256': {'membership.jsonl': ec.sha256(membership), 'frame.jsonl': ec.sha256(p['frame']),
                          'vectors-sentence.npy': ec.sha256(p['vectors']), 'pl03_candidates.jsonl': ec.sha256(pl03)},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'population': got, 'documents': len(doc_ids), 'foreign_donor_sentences': len(donors),
        'reading': read_['reading'], 'killed': read_['killed'], 'named': read_['named'], 'beside': read_['beside'],
        'label': LABEL, 'limits': LIMITS,
        'kill': {'a_far_centred_W_sentence': fw, 'a_far_W_minus_N_centred': fd,
                 'b_far_centred_hit_rate': fn['hit_rate'], 'b_far_centred_excess': fn['excess'],
                 'b_resamples_dropped': fn['resamples_dropped'], 'c_near_centred_W_sentence': nw,
                 'far_floor': FAR_FLOOR, 'hit_floor': HIT_FLOOR, 'near_floor': NEAR_FLOOR},
        'figures': figs, 'doc_ids': doc_ids,
        'settings': {'near_seed': pm.SEED, 'far_seed': pf.FAR_SEED, 'foreign_seed': pf.FOREIGN_SEED,
                     'resample_seed': pc.RESAMPLE_SEED, 'draws': pc.DRAWS, 'top_count': TOP_COUNT,
                     'min_size': pl.MIN_SIZE},
        'seconds': round(time.time() - t0, 1),
    }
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
    r.add_argument('--pl03')
    a = ap.parse_args(argv)
    res = run(a.root, a.membership, a.out, a.pl03)
    print(json.dumps({'reading': res['reading'], 'killed': res['killed'], 'named': res['named'],
                      'beside': res['beside'], 'kill': res['kill']}, indent=2))


if __name__ == '__main__':
    main()
