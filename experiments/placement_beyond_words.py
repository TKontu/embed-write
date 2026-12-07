"""PL-09: the placement score beyond shared words, on plants (D-049 item 3; D-050 check; no provider call).

Caller: its own command line; unwired by design (the reading against OP-01's marks wires the placement modules)::

    OMP_NUM_THREADS=2 python -m experiments.placement_beyond_words check --root ROOT --membership M
    OMP_NUM_THREADS=2 python -m experiments.placement_beyond_words run   --root ROOT --membership M --out OUT

``ROOT`` as PL-01/PL-02 (the private output folder); ``M`` is MV-11's ``membership.jsonl``; ``OUT`` is private
(``moves/pl09-r313``). ``check`` verifies the pins and re-derives PL-01's, PL-02's and PL-03's figures; it computes and
prints no stratum figure and writes nothing. ``run`` does the same check and then the figures.

Criteria are frozen in row PL-09 of ``docs/todo-09-corpus.md`` (D-034). Reused unchanged: ``placement_candidates``
(``misfit_vec``, ``misfit_tfidf``, ``verdict``, ``auc``, ``boot_auc``), ``planted_misplacement`` (``hosts``,
``draw_doc``, ``plant``, ``place``, ``resample_index``), ``placement_recovery`` (population, neighbours, tokens),
``placement_reread.words`` (the word tokenizer; importing it makes no provider call) and ``service.review_placement``
(``eligible_flags``, ``eligible_sentence``, ``show``, ``_span``, ``_source_paragraphs``).

Choices this file makes where the row is silent, fixed before the run:

* wm is the float (best - own) / |S|; whether the rule names a paragraph is read on the integer counts. The word arm's
  "strictly highest" compares these floats (equal rationals give equal floats).
* ``best_j`` (the neighbour the rule names) is the first neighbour in source order with the largest count.
* H with word-silent rivals: s competes with the word-silent sentences of the altered q (s is word-silent in the
  stratum); a tie at the top is a miss; with s the only one, the hit is counted with chance 1 (adds 0).
* Percentile intervals drop NaN resamples (counted); an interval over no resample is reported as null.
* ``units.jsonl`` holds the sentence id (not text) of every plant's s and every native.

Memory: one document at a time, vectors memory-mapped, the word sets of one document only; only scalars, flags and
document indices are held for the AUCs and resamples. Machine-computed; no person's judgment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import placement_candidates as pc
from experiments import placement_recovery as pl
from experiments import planted_misplacement as pm
from experiments.moves_inventory import _paths
from experiments.placement_reread import words
from service import review_placement as rp

RESAMPLE_SEED = 20261209
DRAWS = 2000
MIN_UNITS = 300
DROP_SHARE = 0.05
LEFT_OUT_SHARE = 0.05
H_FLOOR, A_FLOOR, B_FLOOR = 0.10, 0.70, 0.60
BAND_NAMES = ('low', 'middle', 'high')

PINS = {
    'moves/paragraphs-r313/membership.jsonl': 'fdcb9589d866f8999c18833d92870105edd3bb43e4a2e942cd04651720990702',
    'epistemic-corpus-v3/frame.jsonl': 'cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab',
    'epistemic-dims/v3-vectors/vectors-sentence.npy': '5e94f8d64bc3fb467b8b12b57a4bb7155a084742fa8bc039b6d331ea6226794d',
    'moves/pl03-r313/results.json': 'f8b5d8c8f6deeebc1cf8253aa95a17ce46ee4520a1e33cc41c72aa8f3a550507',
    'moves/pl03-r313/candidates.jsonl': '830f2dedcc2c13fe923b94a393557fecbe4befdad635127228f6d17ef895f4da',
}
EXPECT = {
    'population_sentences': 28379, 'population_paragraphs': 6138, 'documents': 65, 'interior_sentences': 27707,
    'plants': 6008, 'centred_hits': 3831, 'centred_hit_rate': 0.6376, 'tfidf_hits': 3290, 'centred_ties': 0,
    'tfidf_ties': 0, 'native_sentences': 27707, 'centred_auc': 0.8369, 'tfidf_auc': 0.7779, 'eligible_plants': 4279,
    'eligible_natives': 20164, 'threshold': 0.2488, 'candidates': 938, 'candidate_ids_equal_pinned': True,
}

R1_CANNOT = 'cannot tell at this size'
R1_NOT = 'not shown where the unweighted shared-word rule names no other paragraph'
R1_STRONG = 'the vector score finds plants where the unweighted shared-word rule names no other paragraph'
R1_WEAK = R1_STRONG + ', weakly'
R2_WORDS = 'words alone find plants'
R2_NO_WORDS = "words alone do not find plants at PL-02's and PL-03's bars"
R2_BEATS = 'the vector score beats the word rule'
R2_NOT_BEATS = 'the vector score is not shown to beat the word rule'
LABEL = "machine-planted moves between neighbouring paragraphs; real misplacements not measured; no person's judgment"
SUBSET_LABEL = "a subset reading, not the row's reading"
CANDIDATE_NOTE = ("for a later reading by the operator's marks or a reader; a candidate is not shown to be misplaced, "
                  'and being word-silent does not make it more likely so')
DIFFERENCES = ('paragraphs are sets of population frame sentences, not the displayed source paragraph',
               'the rule reads both neighbours, not the one other paragraph an item showed')
LIMITS = [
    'machine-planted moves between neighbours, the home is always one of the rivals read',
    "the stratum is selected on the word rule, so its plants are a different, harder subset and its figures are not "
    "comparable with PL-02's or PL-03's",
    'the same selection is applied to natives, but word-silent natives are expected to be most natives and word-silent '
    'plants a minority (neither share is known before the run, and both are reported), and the two may differ in '
    'length and kind',
    'B controls |S| in three bands only, and nothing else about kind',
    "the cut points are fixed on the full data and not drawn again in a resample, so B's interval does not carry their "
    'sampling variation (small with 300 or more natives)',
    'B not computable can have a length-coverage cause (plants and natives in different length bands), which more '
    'data of the same kind would not settle; the record says which cause fired',
    "inside the stratum H's chance (1 divided by the size of q) is not conditioned on word status, which biases H low, "
    'so a "not shown" that rests on H is not "absent"',
    "a plant's receiving paragraph q can stand at a document edge with one neighbour (the home), so the word rule has "
    'fewer chances to name another paragraph for plants than for natives, which always have two',
    "the altered and unaltered q differ in size by one sentence (PL-03's limit)",
    'a pass does not show a signal other than lexical or topical similarity',
    'the word rule counts function words of 3 letters or more and reads frame sentences, not displayed paragraphs',
    '"word-silent" is this rule\'s silence only (TF-IDF and any other lexical measure may still speak; (c) reads one '
    'of them)',
    '"not shown where the unweighted shared-word rule names no other paragraph" means not shown at these bars, not '
    'shown absent',
    'a planted sentence is appended last in q', 'the source is assumed well placed', 'one draw',
    "no person's judgment", 'real misplacements not measured', 'nothing here says a reader would agree',
]


# --- word rule -----------------------------------------------------------------------------------------------------

def _union(sets):
    out = set()
    for s in sets:
        out |= s
    return out


def word_fields(wsets: list, q: int, i: int) -> dict:
    """The word rule for sentence ``i`` of paragraph ``q`` in one arrangement (paragraphs of word sets)."""
    S = wsets[q][i]
    n = len(S)
    own = len(S & _union(w for k, w in enumerate(wsets[q]) if k != i))
    nb = pl.neighbours(q, len(wsets))
    counts = [len(S & _union(wsets[j])) for j in nb]
    b = int(np.argmax(counts))
    best = counts[b]
    return {'size': n, 'own': own, 'best': best, 'best_j': nb[b], 'n_neighbours': len(nb),
            'counts': dict(zip(nb, counts)), 'wm': (best - own) / n if n else 0.0,
            'silent': n == 0 or best <= own, 'strict': n > 0 and best < own, 'empty': n == 0}


def _fields(f):
    return {k: f[k] for k in ('size', 'own', 'best', 'best_j', 'wm', 'silent', 'strict', 'empty')}


def doc_units(cen: list, wsets: list, toks: list, idf: dict, hs: list, draws: list):
    """Native units (host-paragraph sentences, unaltered document) and plant units for one document."""
    natives, plants = [], []
    for h in hs:
        mis, best = pc.misfit_vec(cen, h)
        tf, _ = pc.misfit_tfidf(toks, h, idf)
        for i in range(len(cen[h])):
            f = word_fields(wsets, h, i)
            natives.append(dict(_fields(f), h=h, i=i, misfit=mis[i], nb=best[i], tfidf=tf[i],
                                nb_count=f['counts'][best[i]]))
    for h, (s, qd) in zip(hs, draws):
        alt, q = pm.plant(cen, h, s, qd)
        mis, best = pc.misfit_vec(alt, q)
        v = pc.verdict(mis, best[-1])
        altt, _ = pm.plant(toks, h, s, qd)
        tf, tb = pc.misfit_tfidf(altt, q, idf)
        vt = pc.verdict(tf, tb[-1])
        altw, _ = pm.plant(wsets, h, s, qd)
        wf = [word_fields(altw, q, i) for i in range(len(altw[q]))]
        wms = [f['wm'] for f in wf]
        top = max(wms)
        n_top = sum(w == top for w in wms)
        silent_idx = [i for i, f in enumerate(wf) if f['silent']]
        me = len(wms) - 1
        ws_rivals = [mis[i] for i in silent_idx if i != me]
        s_silent = wf[me]['silent']
        plants.append(dict(
            _fields(wf[me]), h=h, s=s, q=q, place=pm.place(s, len(cen[h])), misfit=mis[-1], hit=v['hit'],
            tie=v['tie'], chance=v['chance'], best_other_home=v['best_other'] == h, tfidf=tf[-1],
            tfidf_hit=vt['hit'], tfidf_tie=vt['tie'],
            whit=wms[-1] > max(wms[:-1]), wtie=wms[-1] == max(wms[:-1]),
            wcredit=(1.0 / n_top) if wms[-1] == top else 0.0,
            n_ws=len(silent_idx),
            ws_hit=bool(s_silent and (not ws_rivals or mis[-1] > max(ws_rivals))),
            ws_chance=(1.0 / len(silent_idx)) if s_silent else None))
    return natives, plants


def rule2(text: str, para_text: str) -> bool:
    """D-047 rule 2 as the page applies it: P = show(source paragraph), eligible_sentence(show(t), _span(P, t))."""
    return rp.eligible_sentence(rp.show(text), rp._span(rp.show(para_text), text))


# --- arrays, strata, figures ---------------------------------------------------------------------------------------

def arrays(units: list) -> dict:
    keys = set().union(*(u.keys() for u in units)) if units else set()
    out = {}
    for k in keys:
        vals = [u.get(k) for u in units]
        if k in ('nb', 'best_j', 'h', 'i', 's', 'q', 'size', 'own', 'best', 'd', 'n_ws', 'nb_count'):
            out[k] = np.array(vals, int)
        elif k in ('silent', 'strict', 'empty', 'hit', 'tie', 'whit', 'wtie', 'tfidf_hit', 'tfidf_tie',
                   'best_other_home', 'ws_hit', 'elig', 'rule2'):
            out[k] = np.array(vals, bool)
        elif k in ('misfit', 'tfidf', 'chance', 'wcredit', 'wm'):
            out[k] = np.array(vals, float)
        elif k == 'ws_chance':
            out[k] = np.array([np.nan if x is None else x for x in vals], float)
        else:
            out[k] = vals
    if 'misfit' in out:
        out['mis'] = out['misfit']
    return out


def strata(U: dict) -> dict:
    silent = U['silent']
    return {'silent': silent, 'strict': silent & U['strict'], 'both_silent': silent & (U['tfidf'] <= 0),
            'complement': ~silent}


def _weights(idx, m):
    W = np.zeros((len(idx), m))
    for r, row in enumerate(idx):
        W[r] = np.bincount(row, minlength=m)
    return W


def boot_h(hit, chance, d, idx):
    """(hits - chances) / plants per resample; whole documents move together; NaN when no plant is drawn."""
    hit, chance, d = np.asarray(hit, float), np.asarray(chance, float), np.asarray(d, int)
    m = int(max(idx.max(), d.max(initial=0))) + 1
    hd = np.bincount(d, weights=hit, minlength=m)
    cd = np.bincount(d, weights=chance, minlength=m)
    nd = np.bincount(d, minlength=m).astype(float)
    den = nd[idx].sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (hd[idx].sum(1) - cd[idx].sum(1)) / den, np.nan)


def _ci(f):
    f = np.asarray(f, float)
    f = f[~np.isnan(f)]
    if not len(f):
        return [None, None]
    return [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]


def _fig(point, boot):
    return {'point': None if point is None or (isinstance(point, float) and math.isnan(point)) else float(point),
            'ci95': _ci(boot), 'resamples_dropped': int(np.isnan(boot).sum())}


def h_figure(hit, chance, d, idx):
    hit, chance = np.asarray(hit, float), np.asarray(chance, float)
    n = len(hit)
    point = (hit.sum() - chance.sum()) / n if n else None
    f = _fig(point, boot_h(hit, chance, d, idx))
    f.update(plants=n, hits=int(hit.sum()), hit_rate=float(hit.sum() / n) if n else None,
             mean_chance=float(chance.sum() / n) if n else None)
    return f


def _auc_boot(pos, dpos, neg, dneg, idx):
    if not len(pos) or not len(neg):
        return np.nan, 0, np.full(len(idx), np.nan)
    a, ties = pc.auc(pos, neg)
    return a, ties, pc.boot_auc(pos, dpos, neg, dneg, idx)


def auc_figure(pos, dpos, neg, dneg, idx):
    a, ties, b = _auc_boot(pos, dpos, neg, dneg, idx)
    f = _fig(a, b)
    f.update(positives=int(len(pos)), negatives=int(len(neg)), tied_pairs=ties)
    return f, b


def cut_points(sizes):
    v = sorted(sizes)
    n = len(v)
    if not n:
        return None
    return int(v[math.ceil(n / 3) - 1]), int(v[math.ceil(2 * n / 3) - 1])


def bands(sizes, cuts) -> np.ndarray:
    c1, c2 = cuts
    s = np.asarray(sizes)
    return np.where(s <= c1, 0, np.where(s <= c2, 1, 2))


def banded(P, N, mp, mn, idx, score='mis', minus=None):
    """B (or, with ``minus``, the banded difference of ``score`` minus ``minus``) on the plants ``mp`` against the
    natives ``mn``. Cut points from the natives of the subset, once."""
    n_p, n_n = int(mp.sum()), int(mn.sum())
    out = {'plants': n_p, 'natives': n_n}
    if n_n == 0:
        return dict(out, computable=False, reason='no native', point=None, boot=np.full(len(idx), np.nan),
                    dropped=len(idx), cut_points=None, bands=[], left_out=[])
    cuts = cut_points(N['size'][mn])
    bp, bn = bands(P['size'][mp], cuts), bands(N['size'][mn], cuts)
    info, usable, left = [], [], 0
    for b in range(3):
        k_p, k_n = int((bp == b).sum()), int((bn == b).sum())
        e = {'band': BAND_NAMES[b], 'plants': k_p, 'natives': k_n}
        if k_p and k_n:
            usable.append(b)
        else:
            left += k_p
        info.append(e)
    left_out = [info[b] for b in range(3) if b not in usable]
    reason = None
    if len(usable) < 2:
        reason = 'fewer than two usable bands'
    elif left > LEFT_OUT_SHARE * n_p:
        reason = 'bands left out hold over 5 % of plants'
    out.update(cut_points=list(cuts), left_out=left_out, computable=reason is None, reason=reason)
    sp, dp = P[score][mp], P['d'][mp]
    sn, dn = N[score][mn], N['d'][mn]
    if minus is not None:
        mp2, mn2 = P[minus][mp], N[minus][mn]
    m = int(max(idx.max(), dp.max(initial=0), dn.max(initial=0))) + 1
    W = _weights(idx, m)
    num, den, pnum, pden = np.zeros(len(idx)), np.zeros(len(idx)), 0.0, 0
    for b in usable:
        ib, jb = bp == b, bn == b
        a, ties, boot = _auc_boot(sp[ib], dp[ib], sn[jb], dn[jb], idx)
        info[b].update(auc=float(a), tied_pairs=ties)
        if minus is not None:
            a2, _, boot2 = _auc_boot(mp2[ib], dp[ib], mn2[jb], dn[jb], idx)
            info[b].update(auc_minus=float(a2))
            a, boot = a - a2, boot - boot2
        nb = int(ib.sum())
        pnum += nb * a
        pden += nb
        wb = W[:, dp[ib]].sum(1)
        ok = ~np.isnan(boot) & (wb > 0)
        num += np.where(ok, wb * np.nan_to_num(boot), 0.0)
        den += np.where(ok, wb, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        figs = np.where(den > 0, num / den, np.nan)
    out.update(point=(pnum / pden) if (pden and reason is None) else None, boot=figs,
               dropped=int(np.isnan(figs).sum()), bands=info)
    return out


def reading1(n_plants, n_natives, b_computable, drops, draws, H, H_lo, A, A_lo, D_lo, B, B_lo) -> str:
    if (n_plants < MIN_UNITS or n_natives < MIN_UNITS or not b_computable
            or any(v > DROP_SHARE * draws for v in drops.values())):
        return R1_CANNOT
    if H_lo <= 0 or A_lo <= 0.5 or D_lo <= 0 or B_lo <= 0.5:
        return R1_NOT
    if H >= H_FLOOR and A >= A_FLOOR and B >= B_FLOOR:
        return R1_STRONG
    return R1_WEAK


def reading2(drops, draws, wH, wH_lo, wA, wA_lo, dH_lo, dA_lo):
    if any(v > DROP_SHARE * draws for v in drops.values()):
        return R1_CANNOT, R1_CANNOT
    words_alone = R2_WORDS if (wH_lo > 0 and wH >= H_FLOOR and wA_lo > 0.5 and wA >= A_FLOOR) else R2_NO_WORDS
    beats = R2_BEATS if (dH_lo > 0 and dA_lo > 0) else R2_NOT_BEATS
    return words_alone, beats


def _public(b):
    return {k: v for k, v in b.items() if k != 'boot'}


def stratum(P, N, mp, mn, idx, label=None) -> dict:
    """H, A, D and B on the plants ``mp`` and natives ``mn`` with reading (1)'s rule."""
    mp, mn = np.asarray(mp, bool), np.asarray(mn, bool)
    H = h_figure(P['hit'][mp], P['chance'][mp], P['d'][mp], idx)
    A, Ab = auc_figure(P['mis'][mp], P['d'][mp], N['mis'][mn], N['d'][mn], idx)
    Aw, Awb = auc_figure(P['wm'][mp], P['d'][mp], N['wm'][mn], N['d'][mn], idx)
    Db = Ab - Awb
    D = _fig(A['point'] - Aw['point'] if A['point'] is not None and Aw['point'] is not None else None, Db)
    B = banded(P, N, mp, mn, idx)
    Bf = _fig(B['point'], B['boot'])
    drops = {'H': H['resamples_dropped'], 'A': A['resamples_dropped'], 'D': D['resamples_dropped'],
             'B': B['dropped']}
    r = reading1(int(mp.sum()), int(mn.sum()), B['computable'], drops, len(idx), H['point'], H['ci95'][0],
                 A['point'], A['ci95'][0], D['ci95'][0], Bf['point'], Bf['ci95'][0])
    out = {'plants': int(mp.sum()), 'natives': int(mn.sum()), 'H': H, 'A': A, 'A_wm': Aw, 'D': D,
           'B': dict(_public(B), point=Bf['point'], ci95=Bf['ci95'], resamples_dropped=B['dropped']),
           'reading': r}
    if label:
        out['label'] = label
    return out


def words_block(P, N, mp, mn, idx, label=None) -> dict:
    """Reading (2): the word arm (wm) beside the centred arm on the plants ``mp`` and natives ``mn``."""
    mp, mn = np.asarray(mp, bool), np.asarray(mn, bool)
    d, ch = P['d'][mp], P['chance'][mp]
    wH = h_figure(P['whit'][mp], ch, d, idx)
    cH = h_figure(P['hit'][mp], ch, d, idx)
    dH = _fig((cH['point'] - wH['point']) if cH['point'] is not None else None,
              boot_h(P['hit'][mp].astype(float) - P['whit'][mp], np.zeros(int(mp.sum())), d, idx))
    wA, wAb = auc_figure(P['wm'][mp], d, N['wm'][mn], N['d'][mn], idx)
    cA, cAb = auc_figure(P['mis'][mp], d, N['mis'][mn], N['d'][mn], idx)
    dA = _fig((cA['point'] - wA['point']) if cA['point'] is not None else None, cAb - wAb)
    credit = h_figure(P['wcredit'][mp], ch, d, idx)
    drops = {'wH': wH['resamples_dropped'], 'wA': wA['resamples_dropped'], 'dH': dH['resamples_dropped'],
             'dA': dA['resamples_dropped']}
    if any(v is None for v in (wH['point'], wA['point'])):
        r = (R1_CANNOT, R1_CANNOT)
    else:
        r = reading2(drops, len(idx), wH['point'], wH['ci95'][0] if wH['ci95'][0] is not None else -1, wA['point'],
                     wA['ci95'][0] if wA['ci95'][0] is not None else 0, dH['ci95'][0] if dH['ci95'][0] is not None
                     else -1, dA['ci95'][0] if dA['ci95'][0] is not None else -1)
    out = {'word_H': dict(wH, ties=int(P['wtie'][mp].sum())), 'centred_H': cH, 'centred_minus_word_H': dH,
           'word_auc': wA, 'centred_auc': cA, 'centred_minus_word_auc': dA,
           'word_H_tie_credited_beside': credit, 'words_alone': r[0], 'beats': r[1]}
    if label:
        out['label'] = label
    return out


def _rate(hit, mask):
    n = int(mask.sum())
    return {'plants': n, 'hits': int(hit[mask].sum()), 'hit_rate': float(hit[mask].mean()) if n else None}


def figures_from_units(P, N, idx=None, n_docs=EXPECT['documents'], draws=DRAWS) -> dict:
    """Every figure of the row from the unit arrays; one resample index set for all of them."""
    if idx is None:
        idx = pm.resample_index(n_docs, draws, RESAMPLE_SEED)
    sp, sn = strata(P), strata(N)
    ms, ns = sp['silent'], sn['silent']
    main = stratum(P, N, ms, ns, idx)
    ones_p, ones_n = np.ones(len(P['d']), bool), np.ones(len(N['d']), bool)
    w2 = words_block(P, N, ones_p, ones_n, idx)
    # (a) counts and beside figures
    counts = {}
    for name, U in (('plants', P), ('natives', N)):
        counts[name] = {'all': int(len(U['d'])), 'word_silent': int(U['silent'].sum()),
                        'named': int((~U['silent']).sum()), 'empty': int(U['empty'].sum()),
                        'strict': int(U['strict'].sum())}
    hit = P['hit']
    table = {'silent_hit': int((ms & hit).sum()), 'silent_miss': int((ms & ~hit).sum()),
             'named_hit': int((~ms & hit).sum()), 'named_miss': int((~ms & ~hit).sum())}
    comp = stratum(P, N, sp['complement'], sn['complement'], idx)
    sh = ms & hit
    home = {'stratum_hits': int(sh.sum()), 'best_other_is_home': int((sh & P['best_other_home']).sum())}
    home['share'] = home['best_other_is_home'] / home['stratum_hits'] if home['stratum_hits'] else None
    places = {}
    for pl_ in pm.PLACES:
        m = ms & (np.asarray(P['place']) == pl_)
        places[pl_] = dict(_rate(hit, m), H=h_figure(hit[m], P['chance'][m], P['d'][m], idx)['point'])
    wsc = np.where(ms, P['ws_chance'], 0.0)
    ws_h = h_figure(P['ws_hit'][ms], wsc[ms], P['d'][ms], idx)
    bD = banded(P, N, ms, ns, idx, score='mis', minus='wm')
    bDf = _fig(bD['point'], bD['boot'])
    beside = {
        'counts': counts, 'centred_hit_by_word_status': table,
        'complement': {k: comp[k] for k in ('plants', 'natives', 'H', 'A')},
        'stratum_hits_best_other_home': home, 'stratum_by_place': places,
        'word_H_tie_credited': w2['word_H_tie_credited_beside'],
        'H_word_silent_rivals': ws_h,
        'banded_D': dict(_public(bD), point=bDf['point'], ci95=bDf['ci95'], resamples_dropped=bD['dropped']),
        'cut_points': main['B'].get('cut_points'), 'bands': main['B'].get('bands'),
    }
    strict = stratum(P, N, sp['strict'], sn['strict'], idx)
    both = stratum(P, N, sp['both_silent'], sn['both_silent'], idx)
    pe = P.get('elig', ones_p) if isinstance(P.get('elig'), np.ndarray) else ones_p
    ne = N.get('elig', ones_n) if isinstance(N.get('elig'), np.ndarray) else ones_n
    pr2 = P.get('rule2') if isinstance(P.get('rule2'), np.ndarray) else ones_p
    nr2 = N.get('rule2') if isinstance(N.get('rule2'), np.ndarray) else ones_n
    subsets = {}
    for name, a, b in (('body', pe, ne), ('long', pr2, nr2), ('body_and_long', pe & pr2, ne & nr2)):
        subsets[name] = {'stratum': stratum(P, N, ms & a, ns & b, idx, SUBSET_LABEL),
                         'words': words_block(P, N, a, b, idx, SUBSET_LABEL)}
    return {'reading1': main['reading'], 'main': main,
            'reading2': {'words_alone': w2['words_alone'], 'beats': w2['beats'], 'figures': w2},
            'beside': beside,
            'strict': {k: strict[k] for k in ('plants', 'natives', 'H', 'A')},
            'both_silent': {k: both[k] for k in ('plants', 'natives', 'H', 'A')},
            'subsets': subsets, 'resample': {'seed': RESAMPLE_SEED, 'draws': int(len(idx)),
                                             'documents': int(idx.shape[1])}}


# --- pins, re-derivations, candidates ------------------------------------------------------------------------------

def check_pins(pins: dict):
    for path, want in pins.items():
        got = ec.sha256(path)
        if got != want:
            raise SystemExit(f'pin: {path} sha256 {got} != {want}')


def check_rederived(got: dict):
    diff = {k: (got.get(k), v) for k, v in EXPECT.items() if got.get(k) != v}
    if diff:
        raise SystemExit(f're-derivation differs: {diff}')


CAND_FIELDS = ('sentence_id', 'doc_index', 'misfit', 'neighbour', 'wm', 'own', 'best', 'size', 'eligible_host',
               'rule2_sentence', 'tfidf_misfit')


def write_candidates(cands: list, path, pinned_ids: set) -> list:
    """The word-silent ones among PL-03's candidates; ids only, no text; stops on an id outside the pinned list."""
    out = []
    for c in cands:
        if c['sentence_id'] not in pinned_ids:
            raise SystemExit(f"candidate id outside the pinned list: {c['sentence_id']}")
        if c['silent']:
            out.append({'sentence_id': c['sentence_id'], 'doc_index': c['d'], 'misfit': c['misfit'],
                        'neighbour': c['neighbour'], 'wm': c['wm'], 'own': c['own'], 'best': c['best'],
                        'size': c['size'], 'eligible_host': c['elig'], 'rule2_sentence': c['rule2'],
                        'tfidf_misfit': c['tfidf']})
    with Path(path).open('w', encoding='utf-8') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    return out


# --- run -----------------------------------------------------------------------------------------------------------

def _source(doc_id):
    return rp._source_paragraphs(doc_id)


def collect(root, membership, source=_source, pins=None):
    """One pass over the corpus: pins, units and the re-derived figures (nothing is printed or written)."""
    root = Path(root)
    check_pins({root / k: v for k, v in PINS.items()} if pins is None else pins)
    if pins is None:
        check_pins({Path(membership): PINS['moves/paragraphs-r313/membership.jsonl']})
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
    pop = Counter()
    P, N, doc_ids = [], [], []
    none_spans = Counter()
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
        src = source(d)
        flags = rp.eligible_flags(src)
        dX = np.asarray(X[rows[0][0]:rows[-1][0] + 1], dtype=np.float64)
        base = rows[0][0]
        mean = dX.mean(axis=0)
        cen = [dX[[i - base for i, _ in g]] - mean for g in groups]
        toks = [[pl.tokens(r['text']) for _, r in g] for g in groups]
        wsets = [[words(r['text']) for _, r in g] for g in groups]
        ok, r2 = {}, {}
        for h in hs:
            para_no = keys[h][1]
            if para_no >= len(flags):
                raise SystemExit(f'eligibility: paragraph {para_no} beyond the source ({len(flags)})')
            ok[h] = bool(flags[para_no])
            ptext = rp.show(src[para_no][3])
            for i, (_, r) in enumerate(groups[h]):
                span = rp._span(ptext, r['text'])
                none_spans['host_sentences'] += 1
                none_spans['none_span'] += span is None
                r2[(h, i)] = rp.eligible_sentence(rp.show(r['text']), span)
        nat, pla = doc_units(cen, wsets, toks, idf, hs, draws)
        for u in nat:
            h, i = u['h'], u['i']
            N.append(dict(u, d=k, sentence_id=groups[h][i][1]['sentence_id'], elig=ok[h], rule2=r2[(h, i)],
                          neighbour=list(keys[u['nb']])))
        for u in pla:
            h, s = u['h'], u['s']
            P.append(dict(u, d=k, sentence_id=groups[h][s][1]['sentence_id'], elig=ok[h], rule2=r2[(h, s)]))
        del cen, toks, wsets, dX
    got = {key: int(pop[key]) for key in pm.EXPECT}
    if got != pm.EXPECT:
        raise SystemExit(f'population differs from PL-01: {got} != {pm.EXPECT}')
    Pa, Na = arrays(P), arrays(N)
    thr = float(np.median(Pa['mis'][Pa['hit']]))
    pinned = {json.loads(x)['sentence_id'] for x in (root / 'moves/pl03-r313/candidates.jsonl').read_text(
        encoding='utf-8').splitlines() if x.strip()}
    cand_mask = Na['mis'] >= thr
    cand_ids = {N[j]['sentence_id'] for j in np.flatnonzero(cand_mask)}
    re = dict(got)
    re.update(plants=len(P), centred_hits=int(Pa['hit'].sum()),
              centred_hit_rate=round(float(Pa['hit'].mean()), 4), tfidf_hits=int(Pa['tfidf_hit'].sum()),
              centred_ties=int(Pa['tie'].sum()), tfidf_ties=int(Pa['tfidf_tie'].sum()), native_sentences=len(N),
              centred_auc=round(pc.auc(Pa['mis'], Na['mis'])[0], 4),
              tfidf_auc=round(pc.auc(Pa['tfidf'], Na['tfidf'])[0], 4), eligible_plants=int(Pa['elig'].sum()),
              eligible_natives=int(Na['elig'].sum()), threshold=round(thr, 4), candidates=int(cand_mask.sum()),
              candidate_ids_equal_pinned=cand_ids == pinned)
    check_rederived(re)
    return {'P': P, 'N': N, 'Pa': Pa, 'Na': Na, 'rederived': re, 'threshold': thr, 'pinned': pinned,
            'cand_mask': cand_mask, 'doc_ids': doc_ids, 'rule2_spans': dict(none_spans), 'paths': p}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return None if math.isnan(x) else float(x)
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


UNIT_KEYS_P = ('sentence_id', 'd', 'h', 's', 'q', 'place', 'elig', 'rule2', 'misfit', 'wm', 'size', 'own', 'best',
               'silent', 'strict', 'empty', 'tfidf', 'hit', 'tie', 'chance', 'best_other_home', 'whit', 'wtie',
               'wcredit', 'n_ws', 'ws_hit', 'ws_chance')
UNIT_KEYS_N = ('sentence_id', 'd', 'h', 'i', 'elig', 'rule2', 'misfit', 'wm', 'size', 'own', 'best', 'silent',
               'strict', 'empty', 'tfidf', 'nb', 'nb_count')


def run(root, membership, out, source=_source) -> dict:
    t0 = time.time()
    c = collect(root, membership, source)
    P, N, Pa, Na = c['P'], c['N'], c['Pa'], c['Na']
    figs = figures_from_units(Pa, Na, n_docs=len(c['doc_ids']))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'units.jsonl').open('w', encoding='utf-8') as fh:
        for u in P:
            fh.write(json.dumps(_jsonable(dict({k: u[k] for k in UNIT_KEYS_P}, unit='plant'))) + '\n')
        for u in N:
            fh.write(json.dumps(_jsonable(dict({k: u[k] for k in UNIT_KEYS_N}, unit='native'))) + '\n')
    cands = [N[j] for j in np.flatnonzero(c['cand_mask'])]
    kept = write_candidates(cands, out / 'candidates-beyond-words.jsonl', c['pinned'])
    per_doc = Counter(x['doc_index'] for x in kept)
    per_doc_all = Counter(x['d'] for x in cands)
    names_pointed = sum(x['nb_count'] > x['own'] for x in cands)
    candidates = {
        'pl03_candidates': len(cands), 'word_silent': len(kept),
        'per_document': [{'doc_index': k, 'candidates': per_doc_all[k], 'word_silent': per_doc[k]}
                         for k in range(len(c['doc_ids']))],
        'strict': sum(x['strict'] for x in cands if x['silent']),
        'both_silent': sum(x['tfidf'] <= 0 for x in cands if x['silent']),
        'rule_names_the_vector_neighbour': int(names_pointed), 'note': CANDIDATE_NOTE,
    }
    p = c['paths']
    result = {
        'row': 'PL-09', 'decision': 'D-049 item 3; D-050 check', 'built_by': "machine-computed, no person's judgment",
        'inputs_sha256': {k: v for k, v in PINS.items()},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'rederived': c['rederived'], 'documents': len(c['doc_ids']),
        'reading1': figs['reading1'], 'reading2': figs['reading2']['words_alone'],
        'reading2_beats': figs['reading2']['beats'], 'label': LABEL, 'limits': LIMITS,
        'differences_from_pl08_arm1': list(DIFFERENCES), 'figures': figs, 'candidates': candidates,
        'rule2_spans': c['rule2_spans'],
        'settings': {'plant_seed': pm.SEED, 'resample_seed': RESAMPLE_SEED, 'draws': DRAWS, 'min_units': MIN_UNITS,
                     'floors': {'H': H_FLOOR, 'A': A_FLOOR, 'B': B_FLOOR}, 'drop_share': DROP_SHARE},
        'seconds': round(time.time() - t0, 1),
        'peak_memory_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    del p
    path = out / 'results.json'
    path.write_text(json.dumps(_jsonable(result), indent=2) + '\n', encoding='utf-8')
    (out / 'results.json.sha256').write_text(f'{ec.sha256(path)}  results.json\n', encoding='utf-8')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('check', 'run'):
        r = sub.add_parser(name)
        r.add_argument('--root', required=True)
        r.add_argument('--membership', required=True)
        if name == 'run':
            r.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'check':
        t0 = time.time()
        c = collect(a.root, a.membership)
        print(json.dumps({'check': 'passed', 'rederived': c['rederived'], 'seconds': round(time.time() - t0, 1)},
                         indent=2))
        return
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists; one run only')
    res = run(a.root, a.membership, a.out)
    print(json.dumps({'reading1': res['reading1'], 'reading2': res['reading2'], 'beats': res['reading2_beats'],
                      'seconds': res['seconds'], 'peak_memory_mb': res['peak_memory_mb']}, indent=2))


if __name__ == '__main__':
    main()
