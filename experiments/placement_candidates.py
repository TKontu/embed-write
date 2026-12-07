"""PL-03: placement candidates, a paragraph placement score and their calibration against plants (no provider call).

Caller: its own command line; unwired by design (the reading against OP-01's marks wires it)::

    OMP_NUM_THREADS=2 python -m experiments.placement_candidates run --root ROOT --membership M --out OUT

``ROOT``, ``M`` as PL-01/PL-02; ``OUT`` is private (``moves/pl03-r313``).

Criteria are frozen in row PL-03 of ``docs/todo-09-corpus.md`` (PR #986). Choices this file makes where the row is
silent, fixed before the run:

* Arms: centred (detector) and TF-IDF (rival), PL-02's. Population, plant draw and idf are PL-02's; the run checks
  PL-01's counts and PL-02's figures (plants, centred and TF-IDF hits, ties) and stops on a difference.
* Misfit lists use PL-02's formula for every sentence of a paragraph (best neighbour score minus the score of the
  paragraph without the sentence); ``best`` per sentence is the neighbour with the highest score.
* AUC ties: the count of tied (positive, negative) pairs. Resampled AUCs weight each unit by the number of times its
  document is drawn; a resample with no positive or no negative unit is dropped and counted.
* Candidates use the centred arm. Each candidate's ``neighbour`` is the (section key, paragraph) of the best neighbour.
* Eligible subset: plants whose host is eligible; natives from eligible host paragraphs; paragraph test on plants
  whose host is eligible.

Memory: one document at a time; only scalar scores, document indices and sentence ids are held. Machine-computed;
no expert judgment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import placement_recovery as pl
from experiments import planted_misplacement as pm
from experiments.moves_inventory import _paths

RESAMPLE_SEED = 20261209
DRAWS = 2000
ARMS = ('centred', 'tfidf')
SENT_FLOOR, PARA_FLOOR = 0.70, 0.60
EXPECT_PL02 = {'plants': 6008, 'centred_hits': 3831, 'tfidf_hits': 3290, 'centred_ties': 0, 'tfidf_ties': 0}
LABEL = 'machine-planted calibration; real misplacements not measured'
LIMITS = ['a candidate is not shown to be misplaced', 'the source is assumed mostly well placed', 'one draw',
          'altered and unaltered q differ in size by one sentence']


# --- misfit lists --------------------------------------------------------------------------------------------------

def misfit_vec(paras: list, q: int):
    """PL-02's centroid misfit for every sentence of paragraph ``q``; returns (misfits, best neighbour per sentence)."""
    nb = pl.neighbours(q, len(paras))
    C = np.stack([paras[j].mean(axis=0) for j in nb])
    Q = paras[q]
    loo = pl.loo_centroids(Q)
    mis, best = [], []
    for i, v in enumerate(Q):
        sn = pl.cosine_scorer(v, C)
        mis.append(float(sn.max()) - float(pl.cosine_scorer(v, loo[i][None, :])[0]))
        best.append(nb[int(np.argmax(sn))])
    return mis, best


def misfit_tfidf(paras: list, q: int, idf: dict):
    """PL-02's TF-IDF misfit for every sentence of paragraph ``q`` (token lists per sentence)."""
    nb = pl.neighbours(q, len(paras))
    rivals = [pl._tfidf(Counter(t for s in paras[j] for t in s), idf) for j in nb]
    total = Counter(t for s in paras[q] for t in s)
    mis, best = [], []
    for sent in paras[q]:
        sc = Counter(sent)
        v = pl._tfidf(sc, idf)
        sn = [pl._cos(v, r) for r in rivals]
        mis.append(max(sn) - pl._cos(v, pl._tfidf(total - sc, idf)))
        best.append(nb[int(np.argmax(sn))])
    return mis, best


def verdict(mis, best_last):
    """PL-02's hit and tie verdict for the last sentence (the plant)."""
    return pm._verdict(mis, best_last, len(mis))


def native_vec(paras: list) -> list:
    return [misfit_vec(paras, i) for i in range(len(paras))]


def native_tfidf(paras: list, idf: dict) -> list:
    return [misfit_tfidf(paras, i, idf) for i in range(len(paras))]


def paragraph_score(mis) -> float:
    return max(mis)


# --- AUC and intervals ---------------------------------------------------------------------------------------------

def _weighted_auc(bp, bn, wp, wn, nbins):
    at = np.bincount(bn, weights=wn, minlength=nbins)
    below = np.cumsum(at) - at
    den = wp.sum() * wn.sum()
    if den == 0:
        return np.nan
    return float((wp * (below[bp] + 0.5 * at[bp])).sum() / den)


def _bins(p, n):
    _, inv = np.unique(np.concatenate([p, n]), return_inverse=True)
    return inv[:len(p)], inv[len(p):], int(inv.max()) + 1 if len(inv) else 0


def auc(pos, neg):
    """(Mann-Whitney AUC with mid-ranks, tied pairs)."""
    p, n = np.asarray(pos, float), np.asarray(neg, float)
    bp, bn, k = _bins(p, n)
    at = np.bincount(bn, minlength=k)
    return _weighted_auc(bp, bn, np.ones(len(p)), np.ones(len(n)), k), int(at[bp].sum())


def boot_auc(pos, dpos, neg, dneg, idx) -> np.ndarray:
    """AUC per resample (row of ``idx`` = drawn document indices); units weighted by their document's draw count."""
    p, n = np.asarray(pos, float), np.asarray(neg, float)
    dp, dn = np.asarray(dpos, int), np.asarray(dneg, int)
    bp, bn, k = _bins(p, n)
    m = int(max(idx.max(), dp.max(initial=0), dn.max(initial=0))) + 1
    out = np.empty(len(idx))
    for r, row in enumerate(idx):
        w = np.bincount(row, minlength=m).astype(float)
        out[r] = _weighted_auc(bp, bn, w[dp], w[dn], k)
    return out


def ci(figs):
    f = np.asarray(figs)
    f = f[~np.isnan(f)]
    return float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))


def reading(sent, para, diff) -> str:
    (sp, (slo, shi)), (pp, (plo, phi)), (_dp, (dlo, _dhi)) = sent, para, diff
    killed = (slo <= 0.5 <= shi) or sp < SENT_FLOOR or pp < PARA_FLOOR or (plo <= 0.5 <= phi) or dlo <= 0
    return 'not calibrated' if killed else 'placement candidates calibrated'


# --- run -----------------------------------------------------------------------------------------------------------

def _block(u, idx, mask_p=None, mask_n=None):
    """Sentence and paragraph AUCs (with intervals) per arm and the centred - TF-IDF sentence difference."""
    out, figs = {}, {}
    for a in ARMS:
        mp = np.ones(len(u['dp']), bool) if mask_p is None else mask_p
        mn = np.ones(len(u['dn']), bool) if mask_n is None else mask_n
        res = {}
        for test, pos, neg, dneg, mneg in (('sentence', u['sp'][a], u['sn'][a], u['dn'], mn),
                                           ('paragraph', u['pp'][a], u['pn'][a], u['dp'], mp)):
            P, N = np.asarray(pos)[mp], np.asarray(neg)[mneg]
            point, ties = auc(P, N)
            f = boot_auc(P, np.asarray(u['dp'])[mp], N, np.asarray(dneg)[mneg], idx)
            figs[(a, test)] = f
            res[test] = {'auc': point, 'ci95': list(ci(f)), 'tied_pairs': ties, 'positives': int(len(P)),
                         'negatives': int(len(N)), 'resamples_dropped': int(np.isnan(f).sum())}
        out[a] = res
    d = figs[('centred', 'sentence')] - figs[('tfidf', 'sentence')]
    out['centred_minus_tfidf_sentence'] = {
        'point': out['centred']['sentence']['auc'] - out['tfidf']['sentence']['auc'], 'ci95': list(ci(d))}
    return out


def _deciles(x):
    return [float(v) for v in np.percentile(np.asarray(x, float), np.arange(10, 100, 10))]


def run(root, membership, out, eligible=pm._eligible) -> dict:
    t0 = time.time()
    p = _paths(root)
    member = pl._membership(membership)
    X = np.load(p['vectors'], mmap_mode='r')
    df, n_par = Counter(), 0
    for _, rows in pl._documents(p['frame']):
        _, groups = pl._paragraphs(rows, member)
        for g in groups:
            df.update({t for _, r in g for t in pl.tokens(r['text'])})
            n_par += 1
    idf = {t: math.log(n_par / c) + 1 for t, c in df.items()}
    rng = np.random.default_rng(pm.SEED)
    pop, hits, ties = Counter(), Counter(), Counter()
    u = {'sp': {a: [] for a in ARMS}, 'sn': {a: [] for a in ARMS}, 'pp': {a: [] for a in ARMS},
         'pn': {a: [] for a in ARMS}, 'dp': [], 'dn': [], 'hit_c': [], 'elig_p': [], 'elig_n': [],
         'host_score': {a: [] for a in ARMS}}
    natives = []          # (doc index, sentence id, centred misfit, neighbour key, eligible) per native host sentence
    doc_ids = []
    for d, rows in pl._documents(p['frame']):
        keys, groups = pl._paragraphs(rows, member)
        if not groups:
            continue
        n = len(groups)
        pop['documents'] += n >= 2
        pop['population_paragraphs'] += n
        for h, g in enumerate(groups):
            pop['population_sentences'] += len(g)
            pop['interior_sentences'] += len(g) * (pl.edge_kind(h, n) == 'interior')
        hs = pm.hosts(n)
        if not hs:
            continue
        k = len(doc_ids)
        doc_ids.append(d)
        draws = pm.draw_doc(rng, [len(groups[h]) for h in hs])
        flags = eligible(d)
        dX = np.asarray(X[rows[0][0]:rows[-1][0] + 1], dtype=np.float64)
        base = rows[0][0]
        raw = [dX[[i - base for i, _ in g]] for g in groups]
        mean = dX.mean(axis=0)
        paras = {'centred': [v - mean for v in raw], 'tfidf': [[pl.tokens(r['text']) for _, r in g] for g in groups]}
        nat = {'centred': native_vec(paras['centred']), 'tfidf': native_tfidf(paras['tfidf'], idf)}
        ok = {}
        for h in hs:
            para_no = keys[h][1]
            if para_no >= len(flags):
                raise SystemExit(f'eligibility: paragraph {para_no} beyond the source ({len(flags)})')
            ok[h] = bool(flags[para_no])
            for a in ARMS:
                u['sn'][a].extend(nat[a][h][0])
                u['host_score'][a].append(paragraph_score(nat[a][h][0]))
            u['dn'].extend([k] * len(groups[h]))
            u['elig_n'].extend([ok[h]] * len(groups[h]))
            mis, best = nat['centred'][h]
            for (_, r), m, b in zip(groups[h], mis, best):
                natives.append((k, r['sentence_id'], m, list(keys[b]), ok[h]))
        for h, (s, qd) in zip(hs, draws):
            u['dp'].append(k)
            u['elig_p'].append(ok[h])
            for a in ARMS:
                alt, q = pm.plant(paras[a], h, s, qd)
                mis, best = misfit_vec(alt, q) if a == 'centred' else misfit_tfidf(alt, q, idf)
                v = verdict(mis, best[-1])
                hits[a] += v['hit']
                ties[a] += v['tie']
                if a == 'centred':
                    u['hit_c'].append(v['hit'])
                u['sp'][a].append(mis[-1])
                u['pp'][a].append(paragraph_score(mis))
                u['pn'][a].append(paragraph_score(nat[a][q][0]))
    got = {k: int(pop[k]) for k in pm.EXPECT}
    if got != pm.EXPECT:
        raise SystemExit(f'population differs from PL-01: {got} != {pm.EXPECT}')
    pl02 = {'plants': len(u['dp']), 'centred_hits': hits['centred'], 'tfidf_hits': hits['tfidf'],
            'centred_ties': ties['centred'], 'tfidf_ties': ties['tfidf']}
    if pl02 != EXPECT_PL02 or round(hits['centred'] / len(u['dp']), 4) != 0.6376:
        raise SystemExit(f'PL-02 figures differ: {pl02} != {EXPECT_PL02}')
    idx = pm.resample_index(len(doc_ids), DRAWS, RESAMPLE_SEED)
    ep, en = np.array(u['elig_p']), np.array(u['elig_n'])
    figures = {'all': _block(u, idx), 'eligible': _block(u, idx, ep, en)}
    # candidates (side, centred arm)
    sp_c, hit_c = np.array(u['sp']['centred']), np.array(u['hit_c'], bool)
    thr = float(np.median(sp_c[hit_c]))
    per_doc_n, per_doc_c = Counter(), Counter()
    elig_n_tot = elig_c = 0
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'candidates.jsonl').open('w', encoding='utf-8') as fh:
        for k, sid, m, nbk, ok in natives:
            per_doc_n[k] += 1
            elig_n_tot += ok
            if m >= thr:
                per_doc_c[k] += 1
                elig_c += ok
                fh.write(json.dumps({'sentence_id': sid, 'doc_index': k, 'misfit': m, 'neighbour': nbk,
                                     'eligible_host': ok}) + '\n')
    shares = [per_doc_c[k] / per_doc_n[k] for k in range(len(doc_ids))]
    n_cand = sum(per_doc_c.values())
    candidates = {
        'threshold_median_hit_misfit': thr, 'native_sentences': len(natives), 'candidates': n_cand,
        'share': n_cand / len(natives),
        'share_per_document': {'min': min(shares), 'median': float(np.median(shares)), 'max': max(shares)},
        'per_document': [{'doc_index': k, 'natives': per_doc_n[k], 'candidates': per_doc_c[k]}
                         for k in range(len(doc_ids))],
        'hits_at_or_above': float((sp_c[hit_c] >= thr).mean()), 'plants_at_or_above': float((sp_c >= thr).mean()),
        'eligible': {'native_sentences': elig_n_tot, 'candidates': elig_c,
                     'share': elig_c / elig_n_tot if elig_n_tot else None},
    }
    deciles = {a: {'native_hosts': _deciles(u['host_score'][a]), 'altered_q': _deciles(u['pp'][a])} for a in ARMS}
    c, dd = figures['all']['centred'], figures['all']['centred_minus_tfidf_sentence']
    result = {
        'row': 'PL-03', 'decision': 'D-049 item 3 follow-on', 'frozen': 'PR #986',
        'built_by': 'machine-computed, no expert judgment',
        'inputs_sha256': {'membership.jsonl': ec.sha256(membership), 'frame.jsonl': ec.sha256(p['frame']),
                          'vectors-sentence.npy': ec.sha256(p['vectors'])},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'population': got, 'pl02_rederived': pl02, 'documents': len(doc_ids),
        'eligible_plants': int(ep.sum()), 'figures': figures,
        'kill': {'centred_sentence': c['sentence'], 'centred_paragraph': c['paragraph'],
                 'centred_minus_tfidf_sentence': dd, 'sentence_floor': SENT_FLOOR, 'paragraph_floor': PARA_FLOOR},
        'reading': reading((c['sentence']['auc'], tuple(c['sentence']['ci95'])),
                           (c['paragraph']['auc'], tuple(c['paragraph']['ci95'])),
                           (dd['point'], tuple(dd['ci95']))),
        'label': LABEL, 'limits': LIMITS, 'candidates': candidates, 'deciles': deciles,
        'doc_ids': doc_ids,
        'settings': {'plant_seed': pm.SEED, 'resample_seed': RESAMPLE_SEED, 'draws': DRAWS, 'min_size': pl.MIN_SIZE},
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
    a = ap.parse_args(argv)
    res = run(a.root, a.membership, a.out)
    print(json.dumps({'reading': res['reading'], 'kill': res['kill'], 'pl02_rederived': res['pl02_rederived']},
                     indent=2))


if __name__ == '__main__':
    main()
