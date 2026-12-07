"""PL-13: the epistemic profile on centroid-matched plants (D-051 item 3; no provider call, no reader).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.placement_profile run --root ROOT --membership M --out OUT

``ROOT``, ``M`` as PL-06; ``OUT`` is private (``moves/pl13-r313``). PL-06's results are read from
``OUT/../pl06-r313/results.json`` unless ``--pl06`` names them, PL-05's from ``OUT/../pl05-r313/results.json`` unless
``--pl05``; the run stops if either is absent or its sha256 is not the pinned one.

Criteria are frozen in row PL-13 of ``docs/todo-09-corpus.md`` (D-051 item 3). Population, plants, natives, records,
scores (W, O), AUC and intervals are ``experiments.placement_matched``'s and what it reuses (``pmx.draw_matched``,
``pw.evaluate``, ``pw._records``, ``pw._auc``, ``pw._diff``, ``pf.draw_all``, ``pm.resample_index``); the four
profile scores are ``experiments.moves_zones.ep52_scores``'s under record ``moves_zones_2``; all reused unchanged.
Choices this file makes where the row is silent, fixed before the run:

* Passes: (1) ``pf._records`` for the matched draw (as PL-06); (2) ``pw._records`` with every flag true, collecting
  every population sentence's id and accumulating the natives' centred vectors' sum and cross-product (d x d, an
  aggregate, for the principal directions); (3) ``ep52_scores`` once on every population sentence id (document order,
  paragraph order, sentence order); (4) ``pw.evaluate`` on PL-05's near draw k = 0 and far draw (``pf.draw_all
  (structure, 1)``, PL-05's generators), with the profiles of the document (EP-52, principal, random) taken in the same
  pass; (5) ``pw.evaluate`` on the matched draw (``drop_home=True``, PL-06's), without the native pull (PL-06's
  re-derived figures need none of it). Eligibility in (4) and (5) is ``pm._eligible`` as PL-06.
* Profile of a sentence: its four scores; a sentence without a store row has none (NaN), is counted, and is left out
  of every paragraph mean. Standardised per column by the mean and the deviation (``np.std``, ddof 0) over natives
  with a score. E_own: Euclidean distance of the standardised profile to the mean of the standardised profiles of the
  paragraph's other scored sentences (native: q without x; plant: every sentence of the receiving q as it was). A
  plant or native without a score, or with no other scored sentence in q, has no E; it is counted and left out of
  every comparison with E, and W is read on the same sentences there (``W_common``). The missing stop is on own store
  rows: more than 1 % (strictly) of the natives or of any plant kind's plants without one stops the run.
* W+E: per fold (5, ``doc_folds``: document ids sorted, shuffled by ``default_rng(20261213).permutation``, dealt
  round-robin; plants fold with the receiving document), the training rows' two features standardised by their
  training mean and deviation (ddof 0; a zero deviation read as 1), a two-class ``placement_recovery._fit_softmax``
  (L2 0.01, 400 steps, step 0.5, PL-01's numpy fit, untuned) fitted on plants (1) and natives (0) of the training
  documents; the held-out value is the class-1 minus class-0 logit. Each kind (matched, far, near) and each base (W,
  O) is fitted on its own plants and the same natives.
* Kill differences are paired per resample of ``pm.resample_index(65, 2000, 20261209)`` (``pw._diff``).
* Controls: the principal directions are the top four eigenvectors (``np.linalg.eigh``) of the covariance of the
  natives' centred vectors (the document mean removed, as PL-06's centred rows; covariance about the natives' mean);
  the random directions four standard-normal vectors from ``default_rng(20261214)``, each made unit length. A
  sentence's control profile is its centred vector projected on the four; then as the EP-52 profile. "Beats those two
  controls" (labels the reading, decides nothing): AUC(W+E) minus AUC(W+E with the control E), paired, lower end
  above 0, for each control.
* One-score E per dimension: the absolute standardised difference to the mean of the others (Euclidean in one
  dimension), fitted with W as W+E.
* Share at threshold: under W+E, the threshold is the 938th largest native held-out value (``pw.count_threshold``, as
  PL-05 set W's); the share of matched plants at or above it, beside W's share at PL-05's centred W threshold
  (``threshold_used``).
* Rank correlation: Spearman's (Pearson on mid-ranks, numpy) of E_own and centred W over natives with an E.
* Eligibility: plants by the receiving host, natives by their host (PL-04's split); W, W+E (the fit on all rows,
  read on the eligible ones) and their paired difference.
* Re-derivation (stops on any difference): matched centred W sentence AUC 0.7363 to four decimals, 6,007 plants with 1
  host skipped, 1,979 centred naming hits.

Memory: one document at a time; held across documents only scalar scores, document indices, sentence ids (for the
EP-52 call) and the four scores per population sentence (and the d x d aggregate above). Machine-computed; the
profile scores are LLM-built probes, no person's judgment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import placement_candidates as pc
from experiments import placement_far as pf
from experiments import placement_matched as pmx
from experiments import placement_recovery as pl
from experiments import placement_wide as pw
from experiments import planted_misplacement as pm
from experiments.moves_inventory import _paths

DOCUMENTS = 65
FOLDS = 5
FOLD_SEED = 20261213
RAND_SEED = 20261214
L2 = 0.01
DIFF_BAR = 0.01
MISSING_BAR = 0.01
PL06_SHA256 = '4b40571b29510070910f7fd2784168e57a631cd8ebaf527c17085927d95d8c6d'
EXPECT = {'W': 0.7363, 'plants': 6007, 'skipped': 1, 'hits': 1979}
LABEL = 'machine-planted calibration; real misplacements not measured; LLM-built epistemic scores'
READINGS = {'none': 'the epistemic profile adds to placement on matched plants',
            'b': 'the epistemic profile adds to placement on matched plants, weakly',
            'a': 'the epistemic profile adds nothing to W on matched plants'}
LIMITS = ['"adds" is not specific to the epistemic labels unless W+E beats those two controls',
          'planted, not real, and the plants are copies',
          'the scores are LLM-built probes on the same stored vectors, so E is not independent of W, and "adds" means '
          'the labelled directions weigh something the centroid cosine does not',
          "the probes were trained on sentences of these documents (each sentence's own fold held out, other "
          'documents in training, as record `moves_zones_2` states for its rival)',
          "a matched plant shares its home's topic by construction, so a gain here may not carry to far plants (read "
          'beside)',
          'one draw',
          "the 0.01 bar was set with PL-06's W minus O (+0.0806) in view",
          'the combination is fitted, W is not, so the comparison favours W+E slightly (the fit is held out by '
          'document to bound it)']
VARIANTS = ('ep52', 'principal', 'random')


# --- profile misfit ------------------------------------------------------------------------------------------------

def _dist(x, rows):
    x = np.asarray(x, float)
    rows = np.asarray(rows, float)
    rows = rows[~np.isnan(rows).any(axis=1)] if rows.size else rows.reshape(0, len(x))
    if np.isnan(x).any() or not len(rows):
        return float('nan')
    return float(np.linalg.norm(x - rows.mean(axis=0)))


def e_native(P, i) -> float:
    """Distance of row i of paragraph P to the mean of P's other scored rows."""
    P = np.asarray(P, float)
    return _dist(P[i], np.delete(P, i, axis=0))


def e_plant(Pq, x) -> float:
    """Distance of a plant x to the mean of the receiving paragraph as it was (every scored row)."""
    return _dist(x, Pq)


def standardiser(rows):
    rows = np.asarray(rows, float)
    ok = rows[~np.isnan(rows).any(axis=1)]
    sd = ok.std(axis=0)
    return ok.mean(axis=0), np.where(sd > 0, sd, 1.0)


def e_scores(prof, nat_keys, plant_keys, cols=None):
    """(E natives, E plants). ``prof[k][p]`` = (sentences, dims) of document k, paragraph p; natives (k, q, i), plants
    (k, q, h, s). Standardised over the natives; ``cols`` restricts to those dimensions."""
    sel = slice(None) if cols is None else list(cols)
    mu, sd = standardiser([prof[k][q][i] for k, q, i in nat_keys])
    Z = lambda a: ((np.asarray(a, float) - mu) / sd)[..., sel]  # noqa: E731
    En = np.array([e_native(Z(prof[k][q]), i) for k, q, i in nat_keys])
    Ep = np.array([e_plant(Z(prof[k][q]), Z(prof[k][h][s])) for k, q, h, s in plant_keys])
    return En, Ep


# --- held-out combination ------------------------------------------------------------------------------------------

def doc_folds(doc_ids, k: int = FOLDS, seed: int = FOLD_SEED) -> np.ndarray:
    """Fold per document index: ids sorted, shuffled, dealt round-robin."""
    order = sorted(range(len(doc_ids)), key=lambda i: doc_ids[i])
    perm = np.random.default_rng(seed).permutation(len(doc_ids))
    out = np.empty(len(doc_ids), int)
    for j, p in enumerate(perm):
        out[order[p]] = j % k
    return out


def fit(X, y):
    return pl._fit_softmax(X, np.asarray(y, int), classes=2, l2=L2)


def heldout(X, y, doc, fold_of_doc, fit=fit) -> np.ndarray:
    """Held-out class-1 minus class-0 logit per row; rows fold with their document."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    f = np.asarray(fold_of_doc)[np.asarray(doc, int)]
    out = np.full(len(y), np.nan)
    for g in range(int(f.max()) + 1):
        tr, te = f != g, f == g
        if not te.any():
            continue
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        Wt, b = fit((X[tr] - mu) / sd, y[tr])
        Z = ((X[te] - mu) / sd) @ Wt + b
        out[te] = Z[:, 1] - Z[:, 0]
    return out


def compare(base_p, e_p, dp, base_n, e_n, dn, fold, idx, elig=None):
    """Figures for base, base+E and E alone on the rows with an E. ``elig`` = (plants, natives) masks, optional.

    Returns (figures, resampled AUC arrays keyed 'base', 'combo', 'E')."""
    base_p, e_p, base_n, e_n = (np.asarray(a, float) for a in (base_p, e_p, base_n, e_n))
    dp, dn = np.asarray(dp, int), np.asarray(dn, int)
    okp, okn = ~np.isnan(e_p), ~np.isnan(e_n)
    X = np.vstack([np.column_stack([base_p[okp], e_p[okp]]), np.column_stack([base_n[okn], e_n[okn]])])
    y = np.r_[np.ones(okp.sum(), int), np.zeros(okn.sum(), int)]
    d = np.r_[dp[okp], dn[okn]]
    c = heldout(X, y, d, fold)
    cp, cn = c[:okp.sum()], c[okp.sum():]
    out, boots = {}, {}
    for name, p, n in (('base', base_p[okp], base_n[okn]), ('combo', cp, cn), ('E', e_p[okp], e_n[okn])):
        out[name], boots[name] = pw._auc(p, dp[okp], n, dn[okn], idx)
    out['diff'] = pw._diff(out['combo'], boots['combo'], out['base'], boots['base'])
    out['without_E'] = {'plants': int((~okp).sum()), 'natives': int((~okn).sum())}
    if elig is not None:
        ep, en = np.asarray(elig[0], bool)[okp], np.asarray(elig[1], bool)[okn]
        el = {}
        eb = {}
        for name, p, n in (('base', base_p[okp], base_n[okn]), ('combo', cp, cn)):
            el[name], eb[name] = pw._auc(p[ep], dp[okp][ep], n[en], dn[okn][en], idx)
        el['diff'] = pw._diff(el['combo'], eb['combo'], el['base'], eb['base'])
        out['eligible'] = el
    boots['values'] = (cp, cn)
    return out, boots


def midranks(a) -> np.ndarray:
    a = np.asarray(a, float)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    ends = np.cumsum(cnt)
    return (ends - (cnt - 1) / 2.0)[inv]


def spearman(a, b) -> float:
    return float(np.corrcoef(midranks(a), midranks(b))[0, 1])


# --- reading and stops ---------------------------------------------------------------------------------------------

def reading(point: float, lo: float) -> dict:
    killed = []
    if lo <= 0:
        killed.append('a')
    if point < DIFF_BAR:
        killed.append('b')
    key = 'a' if 'a' in killed else 'b' if killed else 'none'
    return {'reading': READINGS[key], 'killed': killed, 'label': LABEL}


def specific(ci_principal, ci_random) -> bool:
    """W+E beats both controls: each paired interval's lower end above 0 (labels the reading, decides nothing)."""
    return ci_principal[0] > 0 and ci_random[0] > 0


def check_rederived(got: dict):
    r = {k: round(v, 4) if isinstance(v, float) else v for k, v in got.items()}
    if r != EXPECT:
        raise SystemExit(f'PL-06 re-derivation differs: {r} != {EXPECT}')


def check_missing(missing: int, total: int, what: str):
    if total and missing / total > MISSING_BAR:
        raise SystemExit(f'{what}: {missing} of {total} without a store row (over 1 %)')


def read_pl06(path) -> Path:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f'PL-06 results absent: {path}')
    if ec.sha256(path) != PL06_SHA256:
        raise SystemExit('PL-06 results sha256 differs')
    return path


# --- run -----------------------------------------------------------------------------------------------------------

class _AllTrue:
    def __len__(self):
        return 10 ** 9

    def __getitem__(self, i):
        return True


def _keys(draws_far, draws_near, structure):
    """Natives (k, q, i) in ``pw.evaluate`` order; plants (k, q, h, s) of a far-style draw and of the near draw."""
    nat = [(k, q, i) for k, sizes in enumerate(structure) for q in pm.hosts(len(sizes)) for i in range(sizes[q])]
    far = [(k, q, h, s) for k, row in enumerate(draws_far) for q, it in zip(pm.hosts(len(structure[k])), row)
           if it is not None for h, s in [it]]
    near = [(k, h - 1 if qd == 0 else h + 1, h, s) for k, row in enumerate(draws_near)
            for h, (s, qd) in zip(pm.hosts(len(structure[k])), row)]
    return nat, far, near


def run(root, membership, out, pl06=None, pl05=None, eligible=pm._eligible) -> dict:
    from experiments import moves_zones as mz
    t0 = time.time()
    p = _paths(root)
    out = Path(out)
    if out.exists():
        raise SystemExit(f'refused: {out} exists')
    pl06 = read_pl06(Path(pl06) if pl06 else out.parent / 'pl06-r313' / 'results.json')
    pl05 = Path(pl05) if pl05 else out.parent / 'pl05-r313' / 'results.json'
    thresholds = pmx.read_pl05(pl05)
    record = mz.load_record(gate=mz.GATE_2)
    member = pw.pl._membership(membership)
    X = np.load(p['vectors'], mmap_mode='r')
    idf, got, structure, doc_ids = pf._structure_pass(p, member)
    if got != pm.EXPECT:
        raise SystemExit(f'population differs from PL-01: {got} != {pm.EXPECT}')
    if len(doc_ids) != DOCUMENTS:
        raise SystemExit(f'population documents with hosts: {len(doc_ids)} != {DOCUMENTS}')
    draws = pf.draw_all(structure, 1)
    m = pmx.draw_matched(pf._records(p, member, X, doc_ids, None), draws['far'])
    # pass 2: sentence ids and the natives' covariance
    sids, s1, s2, nn = [], None, None, 0
    for rec in pw._records(p, member, X, doc_ids, lambda d: _AllTrue()):
        sids.append(rec['sids'])
        for q in pm.hosts(len(rec['centred'])):
            C = rec['centred'][q]
            s1 = C.sum(axis=0) if s1 is None else s1 + C.sum(axis=0)
            s2 = C.T @ C if s2 is None else s2 + C.T @ C
            nn += len(C)
    mean = s1 / nn
    cov = s2 / nn - np.outer(mean, mean)
    _, vecs = np.linalg.eigh(cov)
    dirs = {'principal': vecs[:, ::-1][:, :4].copy(),
            'random': np.random.default_rng(RAND_SEED).standard_normal((len(mean), 4))}
    dirs['random'] /= np.linalg.norm(dirs['random'], axis=0, keepdims=True)
    del s2, cov, vecs
    # pass 3: EP-52 scores
    all_ids = [i for doc in sids for para in doc for i in para]
    ep, ep_counts = mz.ep52_scores(record, root, all_ids)
    nan4 = [float('nan')] * 4
    prof = {'ep52': [[np.array([ep.get(i, nan4) for i in para], float) for para in doc] for doc in sids]}
    del ep
    for v in ('principal', 'random'):
        prof[v] = []
    # pass 4: PL-05's near and far draws, control profiles alongside

    def tap():
        for k, rec in enumerate(pw._records(p, member, X, doc_ids, eligible)):
            for v in ('principal', 'random'):
                prof[v].append([c @ dirs[v] for c in rec['centred']])
            yield rec
    u5 = pw.evaluate(tap(), {'near': [draws['near'][0]], 'far': draws['far']}, {}, idf, kinds=('near', 'far'))
    um = pw.evaluate(pw._records(p, member, X, doc_ids, eligible), {'far': m['draws']}, {}, idf, kinds=('far',))
    idx = pm.resample_index(len(doc_ids), pc.DRAWS, pc.RESAMPLE_SEED)
    nat, matched_keys, near_keys = _keys(m['draws'], draws['near'][0], structure)
    far_keys = _keys(draws['far'], draws['near'][0], structure)[1]
    # missing store rows
    P = prof['ep52']
    miss = {'natives': int(sum(np.isnan(P[k][q][i]).any() for k, q, i in nat)), 'natives_total': len(nat)}
    for kind, keys in (('matched', matched_keys), ('far', far_keys), ('near', near_keys)):
        miss[kind] = int(sum(np.isnan(P[k][h][s]).any() for k, q, h, s in keys))
        miss[f'{kind}_total'] = len(keys)
    check_missing(miss['natives'], len(nat), 'natives')
    for kind in ('matched', 'far', 'near'):
        check_missing(miss[kind], miss[f'{kind}_total'], f'{kind} plants')
    # re-derivation
    dn = np.array(um['dn'], int)
    src = um['far']
    dp = np.array(src['dp'], int)
    nat_c = {s: np.array(um['nat']['centred'][s]) for s in ('W', 'O')}
    w_auc, _ = pw._auc(src['centred']['W'], dp, nat_c['W'], dn, idx)
    check_rederived({'W': w_auc['auc'], 'plants': len(dp), 'skipped': um['far_skipped'],
                     'hits': int(np.sum(src['centred']['hit']))})
    if len(nat) != len(dn) or len(matched_keys) != len(dp) or len(near_keys) != len(u5['near']['dp']) \
            or len(far_keys) != len(u5['far']['dp']):
        raise SystemExit('key order differs from the evaluation')
    fold = doc_folds(doc_ids)
    elig = (np.array(src['elig'], bool), np.array(um['elig_n'], bool))
    E = {v: e_scores(prof[v], nat, matched_keys) for v in VARIANTS}
    main, mb = compare(src['centred']['W'], E['ep52'][1], dp, nat_c['W'], E['ep52'][0], dn, fold, idx, elig=elig)
    read_ = reading(main['diff']['point'], main['diff']['ci95'][0])
    controls, cb = {}, {}
    for v in ('principal', 'random'):
        fig, b = compare(src['centred']['W'], E[v][1], dp, nat_c['W'], E[v][0], dn, fold, idx)
        controls[v] = {'fig': fig, 'ep52_minus_control': pw._diff(main['combo'], mb['combo'], fig['combo'],
                                                                  b['combo'])}
    spec = specific(controls['principal']['ep52_minus_control']['ci95'],
                    controls['random']['ep52_minus_control']['ci95'])
    beside = {'E_alone': {**main['E'], 'lower_end_above_half': main['E']['ci95'][0] > 0.5}}
    beside['O_matched'] = compare(src['centred']['O'], E['ep52'][1], dp, nat_c['O'], E['ep52'][0], dn, fold,
                                  idx)[0]
    for kind, keys in (('far', far_keys), ('near', near_keys)):
        ks = u5[kind]
        kdp = np.array(ks['dp'], int)
        Ek = e_scores(prof['ep52'], nat, keys)
        for base in ('W', 'O'):
            beside[f'{base}_{kind}'] = compare(ks['centred'][base], Ek[1], kdp,
                                               np.array(u5['nat']['centred'][base]), Ek[0],
                                               np.array(u5['dn'], int), fold, idx)[0]
    dims = ep_counts['dimensions']
    beside['one_dimension'] = {}
    for j, dname in enumerate(dims):
        Ej = e_scores(prof['ep52'], nat, matched_keys, cols=[j])
        beside['one_dimension'][dname] = compare(src['centred']['W'], Ej[1], dp, nat_c['W'], Ej[0], dn, fold,
                                                 idx)[0]
    okn = ~np.isnan(E['ep52'][0])
    beside['spearman_E_W_natives'] = {'rho': spearman(E['ep52'][0][okn], nat_c['W'][okn]), 'natives': int(okn.sum())}
    cp, cn = mb['values']
    thr = pw.count_threshold(cn)
    w_thr = thresholds['centred']['W']
    beside['share_matched_at_threshold'] = {
        'W_plus_E': {'threshold_count': pw.TOP_COUNT, **thr, 'share': float((cp >= thr['threshold']).mean()),
                     'plants': int(len(cp))},
        'W': {'threshold': w_thr, 'share': float((np.array(src['centred']['W']) >= w_thr).mean()),
              'plants': int(len(dp))}}
    beside['eligible'] = main.pop('eligible')
    beside['controls'] = controls
    beside['W_plus_E_beats_both_controls'] = spec
    figs = {'main': main, 'beside': beside,
            'rederived': {'W': w_auc, 'plants': len(dp), 'skipped': um['far_skipped'],
                          'hits': int(np.sum(src['centred']['hit']))},
            'missing_store_rows': miss, 'ep52_counts': ep_counts,
            'counts': {'natives': len(dn), 'matched_plants': len(dp), 'far_plants': len(far_keys),
                       'near_plants': len(near_keys), 'documents': len(doc_ids)}}
    out.mkdir(parents=True)
    result = {
        'row': 'PL-13', 'decision': 'D-051 item 3',
        'built_by': 'machine-computed; epistemic scores are LLM-built probes; no person\'s judgment',
        'inputs_sha256': {'membership.jsonl': ec.sha256(membership), 'frame.jsonl': ec.sha256(p['frame']),
                          'vectors-sentence.npy': ec.sha256(p['vectors']), 'pl06_results.json': ec.sha256(pl06),
                          'pl05_results.json': ec.sha256(pl05)},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'population': got, 'documents': len(doc_ids),
        'reading': read_['reading'], 'killed': read_['killed'], 'label': LABEL, 'limits': LIMITS,
        'specific_to_epistemic_labels': spec,
        'kill': {'diff_W_plus_E_minus_W': main['diff'], 'W': main['base'], 'W_plus_E': main['combo'],
                 'diff_bar': DIFF_BAR},
        'figures': figs, 'doc_ids': doc_ids,
        'settings': {'fold_seed': FOLD_SEED, 'folds': FOLDS, 'random_seed': RAND_SEED, 'l2': L2,
                     'match_seed': pmx.MATCH_SEED, 'far_seed': pf.FAR_SEED, 'near_seed': pm.SEED,
                     'resample_seed': pc.RESAMPLE_SEED, 'draws': pc.DRAWS},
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
    r.add_argument('--pl06')
    r.add_argument('--pl05')
    a = ap.parse_args(argv)
    res = run(a.root, a.membership, a.out, a.pl06, a.pl05)
    print(json.dumps({'reading': res['reading'], 'killed': res['killed'], 'label': res['label'],
                      'specific': res['specific_to_epistemic_labels'], 'kill': res['kill']}, indent=2))


if __name__ == '__main__':
    main()
