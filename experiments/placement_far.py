"""PL-04: plants from further away, foreign plants and draw stability (D-049 item 3; no provider call).

Caller: its own command line; unwired by design (the reading against OP-01's marks wires the placement modules)::

    OMP_NUM_THREADS=2 python -m experiments.placement_far run --root ROOT --membership M --out OUT

``ROOT``, ``M`` as PL-01/PL-02/PL-03; ``OUT`` is private (``moves/pl04-r313``).

Criteria are frozen in row PL-04 of ``docs/todo-09-corpus.md`` (PR #988). Misfit, native scores, AUC, resampled AUC,
intervals and the per-arm block are ``experiments.placement_candidates``'s, reused unchanged. Choices this file makes
where the row is silent, fixed before the run:

* Population documents (the frame of the foreign draw and of resampling) are the documents with at least one host,
  in frame order, as PL-03's ``doc_ids``; the run checks there are 65 (so ``others`` has 64).
* Draws are made from the structure alone (population paragraph sizes per document) before any scoring, in this
  order: near k = 0..19 (``pm.draw_plants`` with seed 20261208 + k), far, foreign; each kind has its own generator.
* A far or foreign plant is the copied sentence appended as the last sentence of q; the misfit list of altered q is
  ``pc.misfit_vec`` / ``pc.misfit_tfidf``; the sentence score is the plant's misfit, the paragraph score the largest
  misfit of altered q, its negative the native score of q (unaltered). The foreign TF-IDF plant is the donor
  sentence's token list, weighted with PL-02's idf; the centred plant is the donor's raw vector minus the receiving
  document's mean (stated in the row). A far plant in the centred arm is the centred row of h (same document mean).
* Eligibility: near by its home h (as PL-03), far and foreign by q; natives from eligible hosts. Only hosts are looked
  up (as PL-03).
* Re-derivation (draw k = 0 against PL-03/PL-02): the three centred figures rounded to four decimals, PL-02's counts,
  hit rate 0.6376 and PL-03's 938 candidates (natives at or above draw 0's threshold); any difference stops the run.
* "PL-03's threshold 0.2488" is draw 0's threshold (median centred misfit of hit plants), unrounded; shares at or
  above it use the centred arm. Distance bands and threshold side figures use the centred arm.
* Stability: per draw, both arms' sentence AUC, paragraph AUC, hit rate (raw hits over plants, as PL-02's 0.6376) and
  tied plants; the standard deviation over draws is the sample one (ddof = 1). Intervals are given for draw 0 only.
* Far plants by distance: |h - q| in population positions, bands "2", "3-5", "6+"; centred sentence AUC against all
  27,707 natives, point only.

Memory: one document at a time for scoring; held across documents only scalar scores, document indices and one raw
vector and one token list per foreign plant. Machine-computed; no expert judgment.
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
from experiments import placement_candidates as pc
from experiments import placement_recovery as pl
from experiments import planted_misplacement as pm
from experiments.moves_inventory import _paths

FAR_SEED, FOREIGN_SEED = 20261210, 20261211
STAB_DRAWS = 20
KIND_FLOOR, STAB_FLOOR = 0.65, 0.70
ARMS = pc.ARMS
KINDS = ('near', 'far', 'foreign')
DOCUMENTS = 65
EXPECT_PL03 = {'centred_sentence': 0.8369, 'centred_paragraph': 0.7361, 'centred_minus_tfidf_sentence': 0.0590}
EXPECT_CANDIDATES = 938
LABEL = 'machine-planted calibration; real misplacements not measured'
LIMITS = ['planted, not real', 'far and foreign plants differ in topic more than a real misplacement may',
          'one draw each for far and foreign',
          'the kinds are not like for like (near shortens the home, a rival of q, and its q may have one neighbour; '
          'far and foreign leave every rival unaltered and q has two): the reading says whether each kind clears its '
          'bar, not which is easier']


# --- draws (structure only) ----------------------------------------------------------------------------------------

def far_candidates(q: int, n: int) -> list:
    return [h for h in range(n) if abs(h - q) >= 2]


def draw_near(structure, k: int) -> list:
    return pm.draw_plants([[sizes[h] for h in pm.hosts(len(sizes))] for sizes in structure], pm.SEED + k)


def draw_far(structure, seed: int = FAR_SEED):
    """Per document, per host q in source order: (h, s) or None (no candidate; counted, draws nothing)."""
    rng = np.random.default_rng(seed)
    out, skipped = [], 0
    for sizes in structure:
        n, row = len(sizes), []
        for q in pm.hosts(n):
            cand = far_candidates(q, n)
            if not cand:
                row.append(None)
                skipped += 1
                continue
            h = cand[int(rng.integers(len(cand)))]
            row.append((h, int(rng.integers(sizes[h]))))
        out.append(row)
    return out, skipped


def foreign_bound(structure, k: int) -> int:
    return len(structure) - 1


def draw_foreign(structure, seed: int = FOREIGN_SEED) -> list:
    """Per document, per host q: (donor document index, its population paragraph, sentence)."""
    rng = np.random.default_rng(seed)
    out = []
    for k, sizes in enumerate(structure):
        others = [j for j in range(len(structure)) if j != k]
        assert len(others) == foreign_bound(structure, k)
        row = []
        for _q in pm.hosts(len(sizes)):
            d = others[int(rng.integers(len(others)))]
            p = int(rng.integers(len(structure[d])))
            row.append((d, p, int(rng.integers(structure[d][p]))))
        out.append(row)
    return out


def draw_all(structure, draws_n: int = STAB_DRAWS) -> dict:
    near = [draw_near(structure, k) for k in range(draws_n)]
    far, skipped = draw_far(structure)
    return {'near': near, 'far': far, 'far_skipped': skipped, 'foreign': draw_foreign(structure)}


def band(dist: int) -> str:
    return '2' if dist == 2 else '3-5' if dist <= 5 else '6+'


# --- plants and scoring --------------------------------------------------------------------------------------------

def doc_record(raw, toks, eligible) -> dict:
    """Population paragraphs of one document: raw rows, centred rows, token lists and eligibility per paragraph."""
    mean = np.concatenate(raw).mean(axis=0)
    return {'raw': raw, 'mean': mean, 'centred': [v - mean for v in raw], 'tfidf': toks, 'eligible': eligible}


def copy_plant(paras: list, q: int, item):
    """Append a copy of ``item`` to paragraph ``q``; every other paragraph is the same object."""
    alt = list(paras)
    alt[q] = np.vstack([paras[q], np.asarray(item)[None, :]]) if isinstance(paras[q], np.ndarray) \
        else list(paras[q]) + [item]
    return alt


def foreign_item(material: dict, doc: dict, arm: str):
    return material['raw'] - doc['mean'] if arm == 'centred' else material['toks']


def donor_material(docs, foreign) -> dict:
    """{(d, p, s): {'raw', 'toks'}} for the foreign draws; ``docs`` yields records in structure order."""
    need = {}
    for row in foreign:
        for d, p, s in row:
            need.setdefault(d, set()).add((p, s))
    out = {}
    for d, rec in enumerate(docs):
        for p, s in need.get(d, ()):
            out[(d, p, s)] = {'raw': np.array(rec['raw'][p][s]), 'toks': list(rec['tfidf'][p][s])}
    return out


def _arm_lists():
    return {a: [] for a in ARMS}


def _kind():
    return {'sp': _arm_lists(), 'pp': _arm_lists(), 'pn': _arm_lists(), 'dp': [], 'elig': [],
            'hit': _arm_lists(), 'tie': _arm_lists()}


def _score(alt, q, arm, idf):
    return pc.misfit_vec(alt, q) if arm == 'centred' else pc.misfit_tfidf(alt, q, idf)


def _add(unit, mis, best, nat_q, arm):
    unit['sp'][arm].append(mis[-1])
    unit['pp'][arm].append(pc.paragraph_score(mis))
    unit['pn'][arm].append(pc.paragraph_score(nat_q))
    v = pc.verdict(mis, best[-1])
    unit['hit'][arm].append(v['hit'])
    unit['tie'][arm].append(v['tie'])


def evaluate(docs, draws: dict, donors: dict, idf: dict, draws_n: int = STAB_DRAWS) -> dict:
    """Score every kind one document at a time; returns scalar units only."""
    u = {'sn': _arm_lists(), 'dn': [], 'elig_n': [], 'near': [_kind() for _ in range(draws_n)], 'far': _kind(),
         'foreign': _kind(), 'far_skipped': 0}
    u['far']['dist'] = []
    for k, rec in enumerate(docs):
        n = len(rec['centred'])
        hs = pm.hosts(n)
        nat = {'centred': pc.native_vec(rec['centred']), 'tfidf': pc.native_tfidf(rec['tfidf'], idf)}
        for h in hs:
            for a in ARMS:
                u['sn'][a].extend(nat[a][h][0])
            u['dn'].extend([k] * len(rec['centred'][h]))
            u['elig_n'].extend([bool(rec['eligible'][h])] * len(rec['centred'][h]))
        for j in range(draws_n):
            unit = u['near'][j]
            for h, (s, qd) in zip(hs, draws['near'][j][k]):
                unit['dp'].append(k)
                unit['elig'].append(bool(rec['eligible'][h]))
                for a in ARMS:
                    alt, q = pm.plant(rec[a], h, s, qd)
                    mis, best = _score(alt, q, a, idf)
                    _add(unit, mis, best, nat[a][q][0], a)
        for q, item in zip(hs, draws['far'][k]):
            if item is None:
                u['far_skipped'] += 1
                continue
            h, s = item
            unit = u['far']
            unit['dp'].append(k)
            unit['elig'].append(bool(rec['eligible'][q]))
            unit['dist'].append(abs(h - q))
            for a in ARMS:
                alt = copy_plant(rec[a], q, rec[a][h][s])
                mis, best = _score(alt, q, a, idf)
                _add(unit, mis, best, nat[a][q][0], a)
        for q, key in zip(hs, draws['foreign'][k]):
            unit = u['foreign']
            unit['dp'].append(k)
            unit['elig'].append(bool(rec['eligible'][q]))
            for a in ARMS:
                alt = copy_plant(rec[a], q, foreign_item(donors[key], rec, a))
                mis, best = _score(alt, q, a, idf)
                _add(unit, mis, best, nat[a][q][0], a)
    return u


def kind_units(u: dict, kind: str, draw: int = 0) -> dict:
    """The unit dict ``pc._block`` reads, for one kind (near: one draw)."""
    src = u['near'][draw] if kind == 'near' else u[kind]
    return {'sp': src['sp'], 'pp': src['pp'], 'pn': src['pn'], 'dp': src['dp'], 'sn': u['sn'], 'dn': u['dn']}


# --- reading -------------------------------------------------------------------------------------------------------

def _kind_killed(point, lohi) -> bool:
    lo, hi = lohi
    return point < KIND_FLOOR or lo <= 0.5 <= hi


def reading(far, foreign, stab_min, stab_diffs) -> dict:
    killed = [name for name, (p, lohi) in (('far', far), ('foreign', foreign)) if _kind_killed(p, lohi)]
    stab = stab_min < STAB_FLOOR or any(d <= 0 for d in stab_diffs)
    if stab:
        text = 'not stable over draws'
        killed.append('stability')
    elif killed:
        text = 'holds for neighbours only'
    else:
        text = 'placement detection holds beyond the neighbour'
    return {'reading': text, 'killed': killed, 'label': LABEL}


def check_rederived(figs: dict, counts: dict, candidates: int):
    got = {k: round(v, 4) for k, v in figs.items()}
    if got != EXPECT_PL03:
        raise SystemExit(f'PL-03 figures differ: {got} != {EXPECT_PL03}')
    if counts != pc.EXPECT_PL02 or round(counts['centred_hits'] / counts['plants'], 4) != 0.6376:
        raise SystemExit(f'PL-02 counts differ: {counts} != {pc.EXPECT_PL02}')
    if candidates != EXPECT_CANDIDATES:
        raise SystemExit(f'PL-03 candidates differ: {candidates} != {EXPECT_CANDIDATES}')


# --- figures -------------------------------------------------------------------------------------------------------

def _summary(x):
    x = np.asarray(x, float)
    return {'min': float(x.min()), 'median': float(np.median(x)), 'max': float(x.max()),
            'sd': float(x.std(ddof=1)) if len(x) > 1 else None}


def _draw_points(u, j):
    unit, out = u['near'][j], {}
    for a in ARMS:
        out[a] = {'sentence_auc': pc.auc(unit['sp'][a], u['sn'][a])[0],
                  'paragraph_auc': pc.auc(unit['pp'][a], unit['pn'][a])[0],
                  'hits': int(sum(unit['hit'][a])), 'plants': len(unit['dp']),
                  'hit_rate': sum(unit['hit'][a]) / len(unit['dp']), 'tied_plants': int(sum(unit['tie'][a]))}
    sp, hit = np.array(unit['sp']['centred']), np.array(unit['hit']['centred'], bool)
    thr = float(np.median(sp[hit]))
    out['threshold'] = thr
    out['natives_at_or_above'] = int((np.array(u['sn']['centred']) >= thr).sum())
    out['centred_minus_tfidf_sentence'] = out['centred']['sentence_auc'] - out['tfidf']['sentence_auc']
    return out


def summarise(u: dict, n_docs: int, draws: int = pc.DRAWS, check: bool = True) -> dict:
    idx = pm.resample_index(n_docs, draws, pc.RESAMPLE_SEED)
    per_draw = [_draw_points(u, j) for j in range(len(u['near']))]
    sn_c = np.array(u['sn']['centred'])
    thr0 = per_draw[0]['threshold']
    if check:
        n0 = u['near'][0]
        figs0 = {'centred_sentence': per_draw[0]['centred']['sentence_auc'],
                 'centred_paragraph': per_draw[0]['centred']['paragraph_auc'],
                 'centred_minus_tfidf_sentence': per_draw[0]['centred_minus_tfidf_sentence']}
        counts = {'plants': len(n0['dp']), 'centred_hits': int(sum(n0['hit']['centred'])),
                  'tfidf_hits': int(sum(n0['hit']['tfidf'])), 'centred_ties': int(sum(n0['tie']['centred'])),
                  'tfidf_ties': int(sum(n0['tie']['tfidf']))}
        check_rederived(figs0, counts, int((sn_c >= thr0).sum()))
    en = np.array(u['elig_n'], bool)
    kinds = {}
    for kind in KINDS:
        ku = kind_units(u, kind)
        src = u['near'][0] if kind == 'near' else u[kind]
        ep = np.array(src['elig'], bool)
        sp_c = np.array(src['sp']['centred'])
        kinds[kind] = {'plants': len(src['dp']), 'eligible_plants': int(ep.sum()),
                       'tied_plants': {a: int(sum(src['tie'][a])) for a in ARMS},
                       'all': pc._block(ku, idx),
                       'eligible': pc._block(ku, idx, ep, en) if ep.any() and en.any() else None,
                       'share_at_or_above_pl03_threshold': float((sp_c >= thr0).mean()) if len(sp_c) else None}
    far = u['far']
    bands = {}
    for b in ('2', '3-5', '6+'):
        sel = [m for m, d in zip(far['sp']['centred'], far['dist']) if band(d) == b]
        bands[b] = {'plants': len(sel), 'centred_sentence_auc': pc.auc(sel, sn_c)[0] if sel else None}
    thr_max = max(p['threshold'] for p in per_draw)
    stab = {
        'per_draw': per_draw,
        'summary': {f'{a}_{m}': _summary([p[a][m] for p in per_draw]) for a in ARMS
                    for m in ('sentence_auc', 'paragraph_auc', 'hit_rate')},
        'centred_minus_tfidf_sentence': _summary([p['centred_minus_tfidf_sentence'] for p in per_draw]),
        'threshold': _summary([p['threshold'] for p in per_draw]),
        'pl03_candidates_at_or_above_largest_threshold': int(((sn_c >= thr0) & (sn_c >= thr_max)).sum()),
        'largest_threshold': thr_max,
    }
    return {'kinds': kinds, 'far_skipped_hosts': u['far_skipped'], 'far_by_distance': bands, 'stability': stab,
            'pl03_threshold': thr0, 'natives': len(sn_c), 'eligible_natives': int(en.sum())}


# --- run -----------------------------------------------------------------------------------------------------------

def _structure_pass(p, member):
    df, n_par, pop = Counter(), 0, Counter()
    structure, doc_ids = [], []
    for d, rows in pl._documents(p['frame']):
        _, groups = pl._paragraphs(rows, member)
        if not groups:
            continue
        n = len(groups)
        pop['documents'] += n >= 2
        pop['population_paragraphs'] += n
        for h, g in enumerate(groups):
            df.update({t for _, r in g for t in pl.tokens(r['text'])})
            n_par += 1
            pop['population_sentences'] += len(g)
            pop['interior_sentences'] += len(g) * (pl.edge_kind(h, n) == 'interior')
        if pm.hosts(n):
            structure.append([len(g) for g in groups])
            doc_ids.append(d)
    idf = {t: math.log(n_par / c) + 1 for t, c in df.items()}
    return idf, {k: int(pop[k]) for k in pm.EXPECT}, structure, doc_ids


def _records(p, member, X, doc_ids, eligible):
    """Population documents in frame order, one at a time (eligibility only when ``eligible`` is given)."""
    want = set(doc_ids)
    for d, rows in pl._documents(p['frame']):
        if d not in want:
            continue
        keys, groups = pl._paragraphs(rows, member)
        dX = np.asarray(X[rows[0][0]:rows[-1][0] + 1], dtype=np.float64)
        base = rows[0][0]
        raw = [dX[[i - base for i, _ in g]] for g in groups]
        flags_out = [None] * len(groups)
        if eligible is not None:
            flags = eligible(d)
            for h in pm.hosts(len(groups)):
                para_no = keys[h][1]
                if para_no >= len(flags):
                    raise SystemExit(f'eligibility: paragraph {para_no} beyond the source ({len(flags)})')
                flags_out[h] = bool(flags[para_no])
        rec = doc_record(raw, [[pl.tokens(r['text']) for _, r in g] for g in groups], flags_out)
        rec['mean'] = dX.mean(axis=0)              # all frame sentences of the document, as PL-02/PL-03
        rec['centred'] = [v - rec['mean'] for v in raw]
        yield rec


def run(root, membership, out, eligible=pm._eligible) -> dict:
    t0 = time.time()
    p = _paths(root)
    member = pl._membership(membership)
    X = np.load(p['vectors'], mmap_mode='r')
    idf, got, structure, doc_ids = _structure_pass(p, member)
    if got != pm.EXPECT:
        raise SystemExit(f'population differs from PL-01: {got} != {pm.EXPECT}')
    if len(doc_ids) != DOCUMENTS:
        raise SystemExit(f'population documents with hosts: {len(doc_ids)} != {DOCUMENTS}')
    draws = draw_all(structure)
    donors = donor_material(_records(p, member, X, doc_ids, None), draws['foreign'])
    u = evaluate(_records(p, member, X, doc_ids, eligible), draws, donors, idf)
    figs = summarise(u, len(doc_ids))
    k = figs['kinds']
    cs = lambda kind: (k[kind]['all']['centred']['sentence']['auc'],  # noqa: E731
                       tuple(k[kind]['all']['centred']['sentence']['ci95']))
    per = figs['stability']['per_draw']
    read = reading(cs('far'), cs('foreign'), min(q['centred']['sentence_auc'] for q in per),
                   [q['centred_minus_tfidf_sentence'] for q in per])
    result = {
        'row': 'PL-04', 'decision': 'D-049 item 3', 'frozen': 'PR #988',
        'built_by': 'machine-computed, no expert judgment',
        'inputs_sha256': {'membership.jsonl': ec.sha256(membership), 'frame.jsonl': ec.sha256(p['frame']),
                          'vectors-sentence.npy': ec.sha256(p['vectors'])},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'population': got, 'documents': len(doc_ids), 'foreign_donor_sentences': len(donors),
        'reading': read['reading'], 'killed': read['killed'], 'label': LABEL, 'limits': LIMITS,
        'kill': {'far_centred_sentence': k['far']['all']['centred']['sentence'],
                 'foreign_centred_sentence': k['foreign']['all']['centred']['sentence'],
                 'stability_min_centred_sentence': figs['stability']['summary']['centred_sentence_auc']['min'],
                 'stability_min_centred_minus_tfidf': figs['stability']['centred_minus_tfidf_sentence']['min'],
                 'kind_floor': KIND_FLOOR, 'stability_floor': STAB_FLOOR},
        'figures': figs, 'doc_ids': doc_ids,
        'settings': {'near_seeds': [pm.SEED + j for j in range(STAB_DRAWS)], 'far_seed': FAR_SEED,
                     'foreign_seed': FOREIGN_SEED, 'resample_seed': pc.RESAMPLE_SEED, 'draws': pc.DRAWS,
                     'min_size': pl.MIN_SIZE},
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
    print(json.dumps({'reading': res['reading'], 'killed': res['killed'], 'kill': res['kill']}, indent=2))


if __name__ == '__main__':
    main()
