"""ZP-05: does the out-of-order flag find a paragraph that was moved, on documents the order was not fitted on (D-056).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.zone_flag power --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_flag read  --root ROOT --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp05-r313``). Each command refuses a second run;
``read`` refuses without ``power``'s file (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-05 of ``docs/todo-09-corpus.md`` (D-034, D-056). Labels and sequences are ZP-03's,
rebuilt by ``experiments.zone_role.build_sections`` from the inputs record ``zone_context`` hash-checks, with ZP-04's
pins (ZP-03's ``count.json`` and ``part_o_sequences.json``); ZP-03's and ZP-04's modules are reused unchanged.

Points the row leaves silent, fixed here before any figure, deciding nothing beyond the row:
- a document's sections are put in text order by their index in the document (ZP-01's setup), checked against
  their smallest paragraph number: the run stops if the two orders disagree in any document;
- an AUC resample whose plants or natives are empty is left out of the percentiles and counted;
- the beside figures are points (no intervals); the persistence-only and rank-only scores use the main run's plants;
- the independent-zones sets use the kind's raw zone shares (no smoothing), drawn with ``rng.choice(7, p=...)``;
  the model sets draw each zone with ``rng.choice(7, p=row)``;
- the permuted figure permutes the agreed paragraphs of the sections of 2 or more only (those the figures use).

Memory: zone indices, scores and document keys only. Zones are LLM-built (two readers agreed); every figure is
machine-computed; no expert judgment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from experiments import zone_order as zo
from experiments import zone_role as zr
from experiments import zone_sequences as zs

ROW = 'ZP-05'
OTHER = 6
RANK = zo.RANK
KINDS = ('engineering', 'social-science')  # kind index 0 and 1
FOLDS, FOLD_SEED, PLANT_SEED = 5, 20261213, 20261214
DRAWS, BOOT_SEED, PERM_SEED = 2000, 20261215, 20261216
SETS, SET_DRAWS, POWER_SEED, NULL_SEED = 200, 300, 20261217, 20281217
LEVEL, BESIDE_LEVEL = 100.0 * (1 - 0.05 / 2), 95.0
KEY, KEY95 = zs.ci_key(LEVEL), zs.ci_key(BESIDE_LEVEL)
BAR, POWER_BAR, FP_BAR = 0.60, 0.8, 0.05
QUANTILES = (0.95, 0.90, 0.80)
EXPECT = zo.EXPECT
FP_CAVEAT = ('(caveat: the independent-zones false-positive rate of the procedure is over 0.05)')
LIMITS = [
    'a first-order model also scores a broken run of one zone, so the main figure is order and persistence together; '
    'the persistence-only figure beside it is to be read with it',
    'a ceiling: the zones are the agreed labels of two LLM readers, which no single reader of new text will match',
    'the two kinds were chosen for having shown order on these same documents, so the figure is optimistic even held '
    'out by document',
    'machine-moved paragraphs are not real misplacements; a move stays inside its section',
    'only agreed paragraphs, so sequences are broken',
    "a moved paragraph also changes its old neighbours' steps, which the natives do not show",
    'few documents, percentile intervals narrower than nominal',
    'power is fitted on the same sections, so it is overstated (indicative only); it is against 0.5 only',
    'LLM-built labels, agreed by two readers; no expert judgment; one draw']

sha256 = zs.sha256
_json = zr._json
check_rebuilt = zo.check_rebuilt


def _progress(msg):
    print(f'[zone_flag {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


# --- scores ---------------------------------------------------------------------------------------------------------

def _lp(m, a, b) -> float:
    """log2 P(b | a); a None is the start symbol."""
    return float(np.log2(m[0 if a is None else a + 1, b]))


def score(m, z, i) -> float:
    """How much less likely the sequence is with the paragraph at i there than without it."""
    prev = z[i - 1] if i > 0 else None
    s = -_lp(m, prev, z[i])
    if i + 1 < len(z):
        s += -_lp(m, z[i], z[i + 1]) + _lp(m, prev, z[i + 1])
    return s


def move(z, i, j) -> list:
    z2 = list(z[:i]) + list(z[i + 1:])
    z2.insert(j, z[i])
    return z2


def plant_index(rng, n, i) -> int:
    k = int(rng.integers(0, n - 1))
    return k if k < i else k + 1


def _backward(a, b) -> int:
    return int(a != OTHER and b != OTHER and RANK[b] < RANK[a])


def rank_backward(z, i) -> int:
    """Rank-backward steps into and out of position i (``other`` kept, not bridged; it and equal pairs count 0)."""
    return (_backward(z[i - 1], z[i]) if i > 0 else 0) + (_backward(z[i], z[i + 1]) if i + 1 < len(z) else 0)


def persistence(z, i) -> int:
    return sum(z[k] != z[i] for k in (i - 1, i + 1) if 0 <= k < len(z))


# --- folds, models, items -------------------------------------------------------------------------------------------

def ordered(secs) -> list:
    """Documents in sorted-id order, a document's sections in text order (stable)."""
    return sorted(secs, key=lambda s: (s['doc'], s.get('start', 0)))


def folds(secs) -> tuple:
    docs = sorted({s['doc'] for s in secs if len(s['zones']) >= 2})
    perm = np.random.default_rng(FOLD_SEED).permutation(len(docs))
    return docs, {docs[perm[j]]: j % FOLDS for j in range(len(docs))}


def fit(secs) -> np.ndarray:
    return zs.fit_transition([[zs.ZONES[x] for x in s['zones']] for s in secs if len(s['zones']) >= 2])


def fold_models(secs, fold) -> dict:
    return {f: fit([s for s in secs if fold.get(s['doc']) != f and s['doc'] in fold]) for f in range(FOLDS)}


def items(secs, fold, rng) -> dict:
    """Natives and plants of the sections of 3 or more; one plant draw per paragraph from ``rng``, in the row's order.
    Document indices are among the documents contributing natives (sorted id order)."""
    models = fold_models(secs, fold)
    secs = [s for s in ordered(secs) if len(s['zones']) >= 3]
    docs = sorted({s['doc'] for s in secs})
    out = {k: [] for k in ('native_doc', 'native_score', 'native_rank', 'native_pers',
                           'plant_doc', 'plant_score', 'plant_rank', 'plant_pers', 'plant_invisible')}
    for s in secs:
        z, m, d = s['zones'], models[fold[s['doc']]], docs.index(s['doc'])
        n = len(z)
        for i in range(n):
            out['native_doc'].append(d)
            out['native_score'].append(score(m, z, i))
            out['native_rank'].append(rank_backward(z, i))
            out['native_pers'].append(persistence(z, i))
        for i in range(n):
            j = plant_index(rng, n, i)
            z2 = move(z, i, j)
            out['plant_doc'].append(d)
            out['plant_score'].append(score(m, z2, j))
            out['plant_rank'].append(rank_backward(z2, j))
            out['plant_pers'].append(persistence(z2, j))
            out['plant_invisible'].append(z2 == list(z))
    res = {k: np.asarray(v) for k, v in out.items()}
    res['docs'] = docs
    res['sections'] = len(secs)
    return res


# --- AUC ------------------------------------------------------------------------------------------------------------

def auc(nat, pla) -> float:
    """Mann-Whitney AUC with mid-ranks: P(plant > native) + 0.5 P(tie)."""
    nat, pla = np.asarray(nat, float), np.asarray(pla, float)
    if not len(nat) or not len(pla):
        return float('nan')
    ns = np.sort(nat)
    below = np.searchsorted(ns, pla, 'left')
    upto = np.searchsorted(ns, pla, 'right')
    return float((below + 0.5 * (upto - below)).sum() / (len(nat) * len(pla)))


def resampled_auc(dn, sn, dp, sp, n_docs, idx) -> np.ndarray:
    """AUC per resample row of document indices (a drawn document brings its natives and plants)."""
    u = np.unique(np.concatenate([sn, sp]))
    hn, hp = np.zeros((n_docs, len(u))), np.zeros((n_docs, len(u)))
    np.add.at(hn, (np.asarray(dn, int), np.searchsorted(u, sn)), 1)
    np.add.at(hp, (np.asarray(dp, int), np.searchsorted(u, sp)), 1)
    idx = np.asarray(idx)
    w = np.zeros((idx.shape[0], n_docs))
    np.add.at(w, (np.repeat(np.arange(idx.shape[0]), idx.shape[1]), idx.ravel()), 1)
    N, P = w @ hn, w @ hp
    below = np.cumsum(N, 1) - N
    den = P.sum(1) * N.sum(1)
    num = (P * (below + 0.5 * N)).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def interval(vals, levels) -> dict:
    ok = ~np.isnan(vals)
    out = {'resamples_left_out': int((~ok).sum())}
    for lv in levels:
        tail = (100.0 - lv) / 2
        out[zs.ci_key(lv)] = [float(x) for x in np.percentile(vals[ok], [tail, 100.0 - tail])] if ok.any() else None
    return out


def flagged_shares(nat, pla) -> dict:
    out = {}
    for q in QUANTILES:
        th = float(np.quantile(nat, q))
        out[f'q{q:g}'] = {'threshold': th, 'natives': float(np.mean(np.asarray(nat) > th)),
                          'plants': float(np.mean(np.asarray(pla) > th))}
    return out


# --- figures --------------------------------------------------------------------------------------------------------

def permute(secs, seed=PERM_SEED) -> list:
    """Zones permuted across all agreed paragraphs of each document (sorted id order, sections in text order)."""
    rng = np.random.default_rng(seed)
    out = [dict(s, zones=list(s['zones'])) for s in ordered(secs)]
    for d in sorted({s['doc'] for s in out}):
        mine = [s for s in out if s['doc'] == d]
        flat = [x for s in mine for x in s['zones']]
        p = [flat[k] for k in rng.permutation(len(flat))]
        for s in mine:
            s['zones'], p = [int(x) for x in p[:len(s['zones'])]], p[len(s['zones']):]
    return out


def kind_figures(secs, draws=DRAWS, levels=(LEVEL, BESIDE_LEVEL)) -> dict:
    secs = [s for s in ordered(secs) if len(s['zones']) >= 2]
    docs, fold = folds(secs)
    it = items(secs, fold, np.random.default_rng(PLANT_SEED))
    n = len(it['docs'])
    idx = zo.resample_index(n, draws, BOOT_SEED)
    vals = resampled_auc(it['native_doc'], it['native_score'], it['plant_doc'], it['plant_score'], n, idx)
    main = {'point': auc(it['native_score'], it['plant_score'])}
    main.update(interval(vals, levels))
    vis = ~it['plant_invisible']
    pit = items(permute(secs), fold, np.random.default_rng(PLANT_SEED))
    beside = {'auc_visible_only': auc(it['native_score'], it['plant_score'][vis]),
              'invisible_share': float(np.mean(it['plant_invisible'])),
              'flagged': flagged_shares(it['native_score'], it['plant_score']),
              'auc_rank_only': auc(it['native_rank'], it['plant_rank']),
              'auc_persistence_only': auc(it['native_pers'], it['plant_pers']),
              'auc_permuted': auc(pit['native_score'], pit['plant_score'])}
    counts = {'documents': len(docs), 'documents_with_natives': n, 'sections': len(secs),
              'sections_3_or_more': it['sections'], 'paragraphs': sum(len(s['zones']) for s in secs),
              'natives': len(it['native_score']), 'plants': len(it['plant_score']),
              'plants_invisible': int(it['plant_invisible'].sum()),
              'fold_sizes': [sum(v == f for v in fold.values()) for f in range(FOLDS)]}
    return {'auc': main, 'beside': beside, 'counts': counts}


def reading(kind, fig, pw, fp) -> str:
    lo, hi = fig['auc'][KEY]
    if lo > BAR:
        r = f'the flag finds moved paragraphs in {kind}'
    elif lo > 0.5:
        r = f'the flag finds moved paragraphs weakly in {kind}' + ('; the interval includes 0.60' if hi >= BAR else '')
    elif pw < POWER_BAR:
        r = f'cannot tell at this size in {kind}'
    else:
        r = f'the flag does not find moved paragraphs in {kind}'
    return r + (' ' + FP_CAVEAT if fp > FP_BAR else '')


# --- power ----------------------------------------------------------------------------------------------------------

def _simulate(secs, rng, model=None, shares=None) -> list:
    out = []
    for s in secs:
        z = []
        for _ in range(len(s['zones'])):
            p = shares if model is None else model[0 if not z else z[-1] + 1]
            z.append(int(rng.choice(7, p=p)))
        out.append(dict(s, zones=z))
    return out


def kind_power(secs, c, sets=SETS, draws=SET_DRAWS) -> dict:
    secs = [s for s in ordered(secs) if len(s['zones']) >= 2]
    _docs, fold = folds(secs)
    model = fit(secs)
    cnt = np.bincount([x for s in secs for x in s['zones']], minlength=7).astype(float)
    shares = cnt / cnt.sum()
    res = {}
    for name, base, kw in (('power', POWER_SEED, {'model': model}), ('independent_rate', NULL_SEED, {'shares': shares})):
        ok = 0
        for s in range(sets):
            rng = np.random.default_rng(base + 10000 * c + s)
            sim = _simulate(secs, rng, **kw)
            it = items(sim, fold, rng)
            n = len(it['docs'])
            idx = np.random.default_rng(base + 10000 * c + s + 5000).integers(0, n, size=(draws, n))
            ci = interval(resampled_auc(it['native_doc'], it['native_score'], it['plant_doc'], it['plant_score'],
                                        n, idx), (LEVEL,))[KEY]
            ok += ci is not None and ci[0] > 0.5
        res[name] = ok / sets
    return res


# --- real data ------------------------------------------------------------------------------------------------------

def zp03_dir(root) -> Path:
    return Path(root) / 'moves' / 'zp03-r313'


def text_positions(secs, keys) -> dict:
    """(doc, section) -> the section's index in its document; stops if index and smallest paragraph disagree."""
    by_doc = {}
    for k in keys:
        by_doc.setdefault(k[0], []).append(k)
    for d, ks in by_doc.items():
        a = sorted(ks, key=lambda k: (secs[k]['index'], k))
        b = sorted(ks, key=lambda k: (min(secs[k]['paragraphs']), k))
        if a != b:
            raise SystemExit(f'stopped: section index and paragraph order disagree in a document ({len(ks)} sections)')
    return {k: secs[k]['index'] for k in keys}


def _real_data(root, out):
    """ZP-03's sections rebuilt as ``zone_order._real_data`` rebuilds them, keeping each section's text position."""
    import hashlib
    from experiments import moves_zones as mz
    from experiments import zone_context as zc
    from experiments import zone_probe as zp
    root, out = Path(root), Path(out)
    zp03 = zp03_dir(root)
    if sha256(zp03 / 'count.json') != zo.COUNT_SHA256:
        raise SystemExit('stopped: ZP-03 count.json sha256 differs from the pin')
    if sha256(zp03 / 'part_o_sequences.json') != zo.SEQUENCES_SHA256:
        raise SystemExit('stopped: ZP-03 part_o_sequences.json sha256 differs from the pin')
    record, _ = zc.load_record()
    paths = zc.check_inputs(record, root)
    zout = paths['zp01 freeze.json'].parent
    f, _rec, zpaths, zsrc, secs, drawn, wins = zp._setup(root, zout)
    if tuple(zsrc['zones']) + (zp.OTHER,) != zs.ZONES:
        raise SystemExit('stopped: the zone list differs from zone_sequences.ZONES')
    got = zp.collect_labels(zout, wins)
    _both, agreed = zc.agreed_of(got, zp.draw_order(drawn))
    area_of = mz.areas_of(zpaths['frame.jsonl'])
    sections, _dropped = zr.build_sections(drawn, secs, agreed, area_of, f['halves'])
    text = json.dumps(_json(zr._sequences_payload(sections)), indent=1) + '\n'
    if hashlib.sha256(text.encode('utf-8')).hexdigest() != zo.SEQUENCES_SHA256:
        raise SystemExit("stopped: rebuilt sequences differ from ZP-03's part_o_sequences.json")
    pos = text_positions(secs, [(s['doc_key'], s['section']) for s in sections])
    secs_out = [{'doc': s['doc_key'], 'kind': s['area'], 'start': pos[(s['doc_key'], s['section'])],
                 'zones': [zs.ZONES.index(z) for z in s['agreed']['zones']]} for s in sections]
    check_rebuilt(len(agreed), len(secs_out),
                  {k: sum(len(s['zones']) for s in secs_out if s['kind'] == k) for k in KINDS})
    return {'sections': secs_out, 'labels': len(agreed), 'count_sha256': zo.COUNT_SHA256,
            'sequences_sha256': zo.SEQUENCES_SHA256,
            'inputs_sha256': {k: v['sha256'] for k, v in record['inputs'].items() if isinstance(v, dict)}}


def _of(secs, kind):
    return [s for s in secs if s['kind'] == kind]


def _code() -> dict:
    return {Path(m.__file__).name: sha256(m.__file__) for m in (sys.modules[__name__], zo, zr, zs)}


# --- commands -------------------------------------------------------------------------------------------------------

def power_cmd(out, root=None, data=None, sets=SETS, draws=SET_DRAWS) -> dict:
    out = Path(out)
    if (out / 'power.json').exists():
        raise SystemExit('refused: power has run; once only')
    t0 = time.time()
    data = data or _real_data(root, out)
    res = {'row': ROW, 'command': 'power', 'power': {},
           'settings': {'sets': sets, 'resamples': draws, 'seed': POWER_SEED, 'independent_seed': NULL_SEED,
                        'level': LEVEL, 'bar': POWER_BAR, 'smoothing': zs.ALPHA}}
    for c, k in enumerate(KINDS):
        t1 = time.time()
        res['power'][k] = kind_power(_of(data['sections'], k), c, sets, draws)
        res['power'][k]['seconds'] = round(time.time() - t1, 1)
        _progress(f'power {k} done')
    res['code_sha256'] = _code()
    res['seconds'] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    zr._write(out, 'power.json', res)
    return res


def read_cmd(out, root=None, data=None, draws=DRAWS) -> dict:
    out = Path(out)
    if not (out / 'power.json').exists():
        raise SystemExit('refused: power has not written power.json')
    if (out / 'results.json').exists():
        raise SystemExit('refused: read has run; once only')
    t0 = time.time()
    pw = json.loads((out / 'power.json').read_text(encoding='utf-8'))
    data = data or _real_data(root, out)
    kinds = {}
    for k in KINDS:
        fig = kind_figures(_of(data['sections'], k), draws)
        p, fp = pw['power'][k]['power'], pw['power'][k]['independent_rate']
        kinds[k] = dict(fig, power=p, independent_rate=fp, reading=reading(k, fig, p, fp))
    results = {'row': ROW, 'decision': 'D-056', 'command': 'read',
               'built_by': 'LLM-built labels, agreed by two readers; machine-computed figures; no expert judgment',
               'readings': {k: kinds[k]['reading'] for k in KINDS}, 'kinds': kinds, 'limits': LIMITS,
               'power_sha256': sha256(out / 'power.json'),
               'zp03': {'count_sha256': data.get('count_sha256'), 'sequences_sha256': data.get('sequences_sha256'),
                        'labels': data.get('labels')},
               'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
               'settings': {'resamples': draws, 'folds': FOLDS, 'fold_seed': FOLD_SEED, 'plant_seed': PLANT_SEED,
                            'boot_seed': BOOT_SEED, 'perm_seed': PERM_SEED, 'level': LEVEL,
                            'beside_level': BESIDE_LEVEL, 'bar': BAR, 'smoothing': zs.ALPHA,
                            'quantiles': list(QUANTILES)},
               'seconds': round(time.time() - t0, 1)}
    path = zr._write(out, 'results.json', results)
    (out / 'results.json.sha256').write_text(f'{sha256(path)}  results.json\n', encoding='utf-8')
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('power', 'read'):
        s = sub.add_parser(name)
        s.add_argument('--root', required=True)
        s.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'power':
        res = power_cmd(a.out, a.root)
        res = {'power_sha256': sha256(Path(a.out) / 'power.json'), 'seconds': res['seconds']}
    else:
        res = read_cmd(a.out, a.root)
        res = {'readings': res['readings'], 'results_sha256': sha256(Path(a.out) / 'results.json')}
    print(json.dumps(_json(res), indent=1))


if __name__ == '__main__':
    main()
