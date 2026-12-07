"""PL-06: centroid-matched plants for the document-wide placement reading (D-049 item 3; no provider call).

Caller: its own command line; unwired by design (the reading against OP-01's marks wires the placement modules)::

    OMP_NUM_THREADS=2 python -m experiments.placement_matched run --root ROOT --membership M --out OUT

``ROOT``, ``M`` as PL-01..PL-05; ``OUT`` is private (``moves/pl06-r313``). PL-05's results are read from
``OUT/../pl05-r313/results.json`` unless ``--pl05`` names them; the run stops if that file is absent or its sha256 is
not PL-05's.

Criteria are frozen in row PL-06 of ``docs/todo-09-corpus.md`` (PR #992), as amended before any corpus figure (PR #993). Population, records, scores (own, N, W, O
per arm), naming, AUC and intervals are ``experiments.placement_wide``'s (``evaluate`` with ``kinds=('far',)``,
``reps``, ``score_all``, ``name``, ``_auc``, ``_diff``, ``naming_block``); far candidates and PL-05's far draw
``experiments.placement_far``'s; all reused unchanged. Choices this file makes where the row is silent, fixed before
the run:

* Passes: (1) homes, draws and similarity side figures from the centred rows only (``pf._records``, no scoring);
  (2) ``pw.evaluate`` on PL-05's far draw (``pf.draw_far``, the same generator as PL-05's ``draw_all``) for the
  re-derivation and the rank bands; (3) ``pw.evaluate`` on the matched draw, with the native pull computed per
  document on the unaltered record before ``evaluate`` scores that document. The natives of pass (3) are the ones the
  matched figures use (identical to pass (2)'s).
* Similarity for matching: centred rows of the unaltered document as ``pf._records`` yields them; q's centroid is the
  mean of all its rows, a candidate's the mean of its rows with its drawn sentence deleted (``np.delete``); each made
  unit length by its float64 norm; similarity = their float64 dot product. First maximum in ascending candidate order
  (``np.argmax``); a host counts as one tie when two or more candidates equal the maximum exactly.
* The matched draw: ``default_rng(20261212)`` created once, run over documents in frame order, hosts in source order
  and each host's far candidates in ascending order; each candidate c draws s_c = ``integers(size of c)`` (a candidate
  of several hosts draws once per host); the plant is the home's own s_c; a host with no candidate draws nothing.
  All candidate draws are held (indices only) for the native pull.
* Whole-centroid similarity S (no sentence left out) is used only for the neighbours, PL-05's far home and the rank
  bands, as the row words them.
* Native pull per arm: for each host q with a matched plant and each native x of q, x's own home is the first maximum
  of q's centroid with x deleted against each candidate's centroid without its drawn s_c (the same draws as the
  plants; centred arm, for both arms); then ``pw.name`` on ``pw.score_all(x, pw.reps(whole unaltered paragraphs))``
  with that home (hit strictly above every
  other paragraph than q; a tie with the best counted). Per document the sum of host shares and the host count; rate
  = sum of shares / hosts. Naming gain = matched hit rate - pull rate; interval: per resample of
  ``pm.resample_index(65, 2000, 20261209)`` the difference of the two ratios of resampled sums; a resample with no
  plant or no host is dropped and counted; 2.5 / 97.5 percentiles (``pc.ci``). Ties are reported per arm.
* Detection: matched N, W, O sentence AUC per arm against all natives; W - O, W - N per arm and centred - TF-IDF for
  each score, paired per resample. No eligibility split (the row asks for none).
* Thresholds: ``threshold_used`` per arm and score from PL-05's results (centred N is PL-03's 0.248831...); the run
  stops unless the centred ones round to 0.248831, 0.397621, 0.014240. Share of matched plants at or above.
* Similarity side figures over hosts with a matched plant: median of the matched similarity (home without its drawn
  sentence), of S[q, PL-05's far home] (hosts with
  both), of max(S[q, q-1], S[q, q+1]); share with the matched similarity strictly above
  both neighbours' whole S.
* Distance bands (``pf.band``) of matched homes: count, centred W AUC (point) and centred naming hit rate.
* Rank bands of PL-05's far plants: rank = 1 + candidates with strictly greater similarity; top if 3 rank <= n,
  middle if 3 rank <= 2 n, else bottom (n = candidates); count, centred W and O AUC (points), centred hit rate.
* Re-derivation (stops on any difference): PL-05's centred far W and O AUC to four decimals, far plants 6,007 with 1
  host skipped, centred far hits 1,792; matched plants 6,007 with 1 host skipped.

Memory: one document at a time; held across documents only scalar scores, document indices and the fixed homes and
draws. Machine-computed; no expert judgment.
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
from experiments import placement_wide as pw
from experiments import planted_misplacement as pm
from experiments.moves_inventory import _paths
from experiments.placement_wide import _auc, _diff, naming_block

ARMS = pw.ARMS
SCORES = pw.SCORES
DOCUMENTS = 65
MATCH_SEED = 20261212
W_FLOOR, HIT_FLOOR = 0.70, 0.25
PL05_SHA256 = '4565558a26c0d2bc77b9ce1ec343362a82df1664fae6559b838672f612589b11'
EXPECT = {'far_W': 0.9214, 'far_O': 0.9262, 'far_plants': 6007, 'far_skipped': 1, 'far_hits': 1792,
          'matched_plants': 6007, 'matched_skipped': 1}
EXPECT_THRESHOLDS = {'N': 0.248831, 'W': 0.397621, 'O': 0.014240}
LABEL = pw.LABEL
LIMITS = ['planted, not real', 'matched plants are copies',
          "the home is matched in the centred arm's own space, which may make detection harder for that arm (own fit "
          'is high) and naming easier (the home is the paragraph nearest q; the native pull rate allows for it only '
          "as far as natives stand in for a sentence that fits q; a native's home is scored whole and a plant's "
          'without the planted sentence), and the arms are not like for like',
          'the home is matched on its other sentences only, so the planted sentence may be unlike the rest of its '
          'paragraph',
          'one sentence is drawn per candidate and the home follows from those draws, one draw',
          "the rank bands of PL-05's far plants read whole centroids, the far home's own sentence included",
          'similarity of centroids stands in for topic and no one has read the pairs',
          'the source is assumed mostly well placed', 'a candidate is not shown to be misplaced']
WORDS = {'a': 'does not find matched plants', 'b': 'does not name the home beyond the matching',
         'c': 'adds nothing to own fit'}


# --- matching (structure and centred rows only) --------------------------------------------------------------------

def similarity(centred) -> np.ndarray:
    C = np.stack([np.asarray(p, np.float64).mean(axis=0) for p in centred])
    U = C / np.linalg.norm(C, axis=1, keepdims=True)
    return U @ U.T


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def match_host(S, q):
    """(home, tied): the first maximum of S[q, h] over the far candidates in ascending order; (None, False) if none.

    ``S`` here is any (n, n) similarity; used by the rank bands of PL-05's far plants on whole centroids."""
    cand = pf.far_candidates(q, len(S))
    if not cand:
        return None, False
    vals = np.array([S[q, h] for h in cand])
    mx = vals.max()
    return cand[int(np.argmax(vals))], int((vals == mx).sum()) > 1


def _first_max(sims, cand_draws):
    vals = np.asarray(sims, np.float64)
    i = int(np.argmax(vals))
    return cand_draws[i], int((vals == vals[i]).sum()) > 1, float(vals[i])


def match_draws(centred, q, cand_draws, leave_out=None):
    """((home, s_home), tied): q's unit centroid (with sentence ``leave_out`` of q left out, if given) against each
    candidate's unit centroid without its own drawn sentence; first maximum in ascending order."""
    pq = np.asarray(centred[q], np.float64)
    uq = _unit(pq.mean(axis=0) if leave_out is None else np.delete(pq, leave_out, axis=0).mean(axis=0))
    sims = [float(uq @ _unit(np.delete(np.asarray(centred[c], np.float64), s, axis=0).mean(axis=0)))
            for c, s in cand_draws]
    (h, s), tied, _ = _first_max(sims, cand_draws)
    return (h, s), tied


def rank_band(rank: int, n: int) -> str:
    return 'top' if 3 * rank <= n else 'middle' if 3 * rank <= 2 * n else 'bottom'


def draw_matched(docs, far=None) -> dict:
    """First pass: per host every far candidate draws its own sentence (ascending order, one generator); the home is
    the first maximum of q's whole centroid against each candidate's centroid without its drawn sentence; the plant is
    the home's own drawn sentence. All fixed before any scoring; similarity side figures alongside."""
    rng = np.random.default_rng(MATCH_SEED)
    draws, cands, hosts, far_bands = [], [], [], []
    skipped = ties = 0
    for k, rec in enumerate(docs):
        paras = rec['centred']
        n = len(paras)
        S = similarity(paras)
        row, crow = [], []
        for j, q in enumerate(pm.hosts(n)):
            cand = pf.far_candidates(q, n)
            fitem = far[k][j] if far is not None else None
            if fitem is not None:
                rank = 1 + sum(S[q, c] > S[q, fitem[0]] for c in cand)
                far_bands.append(rank_band(int(rank), len(cand)))
            if not cand:
                row.append(None)
                crow.append(None)
                skipped += 1
                continue
            cd = [(c, int(rng.integers(len(paras[c])))) for c in cand]
            (h, s), tied = match_draws(paras, q, cd)
            ties += tied
            row.append((h, s))
            crow.append(cd)
            uq = _unit(np.asarray(paras[q], np.float64).mean(axis=0))
            sim_home = float(uq @ _unit(np.delete(np.asarray(paras[h], np.float64), s, axis=0).mean(axis=0)))
            nb = [float(S[q, q - 1]), float(S[q, q + 1])]
            hosts.append({'doc': k, 'q': q, 'home': h, 'sim_home': sim_home,
                          'sim_far': float(S[q, fitem[0]]) if fitem is not None else None,
                          'sim_nb': max(nb), 'above_nb': bool(sim_home > max(nb)), 'band': pf.band(abs(h - q))})
        draws.append(row)
        cands.append(crow)
    return {'draws': draws, 'cand': cands, 'skipped': skipped, 'ties': ties, 'hosts': hosts, 'far_bands': far_bands}


# --- native pull and evaluation ------------------------------------------------------------------------------------

def native_homes(rec, crow) -> list:
    """Per host (None if no plant): per native x of q, x's own matched home (q's centroid without x)."""
    out = []
    for q, cd in zip(pm.hosts(len(rec['centred'])), crow):
        out.append(None if cd is None else
                   [match_draws(rec['centred'], q, cd, leave_out=i)[0][0] for i in range(len(rec['centred'][q]))])
    return out


def native_pull(rec, crow, idf) -> dict:
    """Per arm: (sum of host shares, hosts, ties) on the unaltered document, every paragraph whole."""
    homes = native_homes(rec, crow)
    out = {}
    for a in ARMS:
        paras = rec[a]
        R = pw.reps(paras, a, idf)
        share = 0.0
        n_hosts = ties = 0
        for q, hs in zip(pm.hosts(len(paras)), homes):
            if hs is None:
                continue
            hits = 0
            for x, h in zip(paras[q], hs):
                nm = pw.name(pw.score_all(x, R, a, idf), q, h)
                hits += nm['hit']
                ties += nm['tie']
            share += hits / len(paras[q])
            n_hosts += 1
        out[a] = (share, n_hosts, ties)
    return out


def evaluate_matched(docs, m, idf, drop_home=True):
    """``m`` is ``draw_matched``'s output (homes, plant draws and every candidate's draw, all fixed)."""
    pull = {a: {'share_sum': [], 'hosts': [], 'ties': []} for a in ARMS}

    def tap():
        for k, rec in enumerate(docs):
            got = native_pull(rec, m['cand'][k], idf)
            for a in ARMS:
                s, h, t = got[a]
                pull[a]['share_sum'].append(s)
                pull[a]['hosts'].append(h)
                pull[a]['ties'].append(t)
            yield rec

    u = pw.evaluate(tap(), {'far': m['draws']}, {}, idf, kinds=('far',), drop_home=drop_home)
    return u, pull


# --- figures -------------------------------------------------------------------------------------------------------

def gain_block(hits, plants, shares, hosts, idx) -> dict:
    """hit rate - pull rate, each a ratio of per-document sums; interval per resample of the shared matrix."""
    hits, plants, shares, hosts = (np.asarray(x, float) for x in (hits, plants, shares, hosts))
    point = hits.sum() / plants.sum() - shares.sum() / hosts.sum()
    dp, dh = plants[idx].sum(1), hosts[idx].sum(1)
    ok = (dp > 0) & (dh > 0)
    f = hits[idx].sum(1)[ok] / dp[ok] - shares[idx].sum(1)[ok] / dh[ok]
    return {'point': float(point), 'ci95': list(pc.ci(f)), 'resamples_dropped': int((~ok).sum()), 'per_resample': f}


def reading(w, w_ci, hit, gain_ci, wo_ci) -> dict:
    killed = []
    if w < W_FLOOR or w_ci[0] <= 0.5:
        killed.append('a')
    if hit < HIT_FLOOR or gain_ci[0] <= 0:
        killed.append('b')
    if wo_ci[0] <= 0:
        killed.append('c')
    out = {'killed': killed, 'label': LABEL, 'named': [], 'beside': []}
    if not killed:
        out['reading'] = 'document-wide placement holds for centroid-matched plants'
    elif 'a' in killed and 'b' in killed:
        out['reading'] = 'document-wide placement does not hold for centroid-matched plants'
        out['beside'] = [WORDS['c']] if 'c' in killed else []
    else:
        out['reading'] = 'document-wide placement holds in part for centroid-matched plants'
        out['named'] = [WORDS[x] for x in killed]
    return out


def check_rederived(got: dict):
    r = {k: round(v, 4) if isinstance(v, float) else v for k, v in got.items()}
    if r != EXPECT:
        raise SystemExit(f'PL-05 re-derivation / matched counts differ: {r} != {EXPECT}')


def read_pl05(path) -> dict:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f'PL-05 results absent: {path}')
    if ec.sha256(path) != PL05_SHA256:
        raise SystemExit('PL-05 results sha256 differs')
    t = json.loads(path.read_text(encoding='utf-8'))['figures']['thresholds']
    thr = {a: {s: t[a][s]['threshold_used'] for s in SCORES} for a in ARMS}
    got = {s: round(thr['centred'][s], 6) for s in SCORES}
    if got != EXPECT_THRESHOLDS:
        raise SystemExit(f'PL-05 thresholds differ: {got} != {EXPECT_THRESHOLDS}')
    return thr


def _per_doc(dp, vals, n_docs):
    return np.bincount(np.asarray(dp, int), weights=np.asarray(vals, float), minlength=n_docs)


def summarise(um, pull, uf, m, n_docs, draws=pc.DRAWS, thresholds=None, check=True) -> dict:
    idx = pm.resample_index(n_docs, draws, pc.RESAMPLE_SEED)
    dn = np.array(um['dn'], int)
    nat = {a: {s: np.array(um['nat'][a][s]) for s in SCORES} for a in ARMS}
    src, far = um['far'], uf['far']
    dp, fdp = np.array(src['dp'], int), np.array(far['dp'], int)
    det, boots = {}, {}
    for s in SCORES:
        det[s] = {'all': {}}
        for a in ARMS:
            det[s]['all'][a], boots[(s, a)] = _auc(src[a][s], dp, nat[a][s], dn, idx)
        if boots[(s, 'centred')] is not None:
            det[s]['all']['centred_minus_tfidf'] = _diff(det[s]['all']['centred'], boots[(s, 'centred')],
                                                         det[s]['all']['tfidf'], boots[(s, 'tfidf')])
    for a in ARMS:
        if boots[('W', a)] is not None:
            for o in ('N', 'O'):
                det[f'W_minus_{o}_{a}'] = _diff(det['W']['all'][a], boots[('W', a)], det[o]['all'][a], boots[(o, a)])
    far_det = {s: {a: _auc(far[a][s], fdp, nat[a][s], dn, idx)[0] for a in ARMS} for s in ('W', 'O')}
    naming = {'all': {a: naming_block(src[a]['hit'], src['chance'], dp, n_docs, idx, draws, src[a]['tie'])
                      for a in ARMS}}
    plants_doc = np.bincount(dp, minlength=n_docs).astype(float)
    pull_out, gain = {}, {}
    for a in ARMS:
        sh, ho = np.array(pull[a]['share_sum'], float), np.array(pull[a]['hosts'], float)
        pull_out[a] = {'rate': float(sh.sum() / ho.sum()) if ho.sum() else None, 'hosts': int(ho.sum()),
                       'ties': int(np.sum(pull[a]['ties']))}
        if len(dp) and ho.sum():
            g = gain_block(_per_doc(dp, src[a]['hit'], n_docs), plants_doc, sh, ho, idx)
            g.pop('per_resample')
            gain[a] = g
    shares = None
    if thresholds is not None:
        shares = {a: {s: {'threshold': thresholds[a][s],
                          'share': float((np.array(src[a][s]) >= thresholds[a][s]).mean())} for s in SCORES}
                  for a in ARMS}
    H = m['hosts']
    sf = [h['sim_far'] for h in H if h['sim_far'] is not None]
    matched_sim = {'hosts': len(H), 'median_sim_home': float(np.median([h['sim_home'] for h in H])) if H else None,
                   'median_sim_far_home': float(np.median(sf)) if sf else None, 'hosts_with_far_home': len(sf),
                   'median_sim_best_neighbour': float(np.median([h['sim_nb'] for h in H])) if H else None,
                   'share_home_above_both_neighbours': float(np.mean([h['above_nb'] for h in H])) if H else None}
    bands = {}
    hb = np.array([h['band'] for h in H])
    for b in ('2', '3-5', '6+'):
        sel = hb == b
        cw = np.array(src['centred']['W'])[sel] if len(hb) else np.array([])
        bands[b] = {'plants': int(sel.sum()),
                    'centred_W_sentence_auc': pc.auc(cw, nat['centred']['W'])[0] if sel.any() else None,
                    'centred_hit_rate': float(np.mean(np.array(src['centred']['hit'])[sel])) if sel.any() else None}
    ranks = {}
    fb = np.array(m['far_bands'])
    for b in ('top', 'middle', 'bottom'):
        sel = fb == b
        row = {'plants': int(sel.sum())}
        for s in ('W', 'O'):
            v = np.array(far['centred'][s])[sel] if len(fb) else np.array([])
            row[f'centred_{s}_sentence_auc'] = pc.auc(v, nat['centred'][s])[0] if sel.any() else None
        row['centred_hit_rate'] = float(np.mean(np.array(far['centred']['hit'])[sel])) if sel.any() else None
        ranks[b] = row
    out = {'detection': det, 'naming': naming, 'native_pull': pull_out, 'naming_gain': gain,
           'shares_at_pl05_thresholds': shares, 'matched_similarity': matched_sim, 'matched_by_distance': bands,
           'far_by_similarity_rank': ranks, 'home_ties': m['ties'],
           'pl05_far': {'detection': far_det, 'plants': len(fdp), 'skipped': uf['far_skipped'],
                        'centred_hits': int(np.sum(far['centred']['hit']))},
           'counts': {'matched_plants': len(dp), 'matched_skipped': um['far_skipped'], 'natives': int(len(dn))}}
    if check:
        check_rederived({'far_W': far_det['W']['centred']['auc'], 'far_O': far_det['O']['centred']['auc'],
                         'far_plants': len(fdp), 'far_skipped': uf['far_skipped'],
                         'far_hits': out['pl05_far']['centred_hits'],
                         'matched_plants': len(dp), 'matched_skipped': um['far_skipped']})
    return out


# --- run -----------------------------------------------------------------------------------------------------------

def run(root, membership, out, pl05=None, eligible=pm._eligible) -> dict:
    t0 = time.time()
    p = _paths(root)
    out = Path(out)
    pl05 = Path(pl05) if pl05 else out.parent / 'pl05-r313' / 'results.json'
    thresholds = read_pl05(pl05)
    member = pw.pl._membership(membership)
    X = np.load(p['vectors'], mmap_mode='r')
    idf, got, structure, doc_ids = pf._structure_pass(p, member)
    if got != pm.EXPECT:
        raise SystemExit(f'population differs from PL-01: {got} != {pm.EXPECT}')
    if len(doc_ids) != DOCUMENTS:
        raise SystemExit(f'population documents with hosts: {len(doc_ids)} != {DOCUMENTS}')
    far, _ = pf.draw_far(structure)
    m = draw_matched(pf._records(p, member, X, doc_ids, None), far)
    uf = pw.evaluate(pw._records(p, member, X, doc_ids, eligible), {'far': far}, {}, idf, kinds=('far',))
    um, pull = evaluate_matched(pw._records(p, member, X, doc_ids, eligible), m, idf)
    figs = summarise(um, pull, uf, m, len(doc_ids), thresholds=thresholds)
    w = figs['detection']['W']['all']['centred']
    wo = figs['detection']['W_minus_O_centred']
    nm = figs['naming']['all']['centred']
    g = figs['naming_gain']['centred']
    read_ = reading(w['auc'], tuple(w['ci95']), nm['hit_rate'], tuple(g['ci95']), tuple(wo['ci95']))
    out.mkdir(parents=True, exist_ok=True)
    result = {
        'row': 'PL-06', 'decision': 'D-049 item 3', 'frozen': 'PR #992',
        'built_by': 'machine-computed, no expert judgment',
        'inputs_sha256': {'membership.jsonl': ec.sha256(membership), 'frame.jsonl': ec.sha256(p['frame']),
                          'vectors-sentence.npy': ec.sha256(p['vectors']), 'pl05_results.json': ec.sha256(pl05)},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'population': got, 'documents': len(doc_ids),
        'reading': read_['reading'], 'killed': read_['killed'], 'named': read_['named'], 'beside': read_['beside'],
        'label': LABEL, 'limits': LIMITS,
        'kill': {'a_matched_centred_W_sentence': w, 'b_matched_centred_hit_rate': nm['hit_rate'],
                 'b_naming_gain_centred': g, 'b_native_pull_centred': figs['native_pull']['centred'],
                 'c_W_minus_O_centred': wo, 'w_floor': W_FLOOR, 'hit_floor': HIT_FLOOR},
        'figures': figs, 'doc_ids': doc_ids,
        'settings': {'match_seed': MATCH_SEED, 'far_seed': pf.FAR_SEED, 'resample_seed': pc.RESAMPLE_SEED,
                     'draws': pc.DRAWS, 'min_size': pw.pl.MIN_SIZE},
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
    r.add_argument('--pl05')
    a = ap.parse_args(argv)
    res = run(a.root, a.membership, a.out, a.pl05)
    print(json.dumps({'reading': res['reading'], 'killed': res['killed'], 'named': res['named'],
                      'beside': res['beside'], 'kill': res['kill']}, indent=2))


if __name__ == '__main__':
    main()
