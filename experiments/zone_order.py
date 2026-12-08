"""ZP-04: characterise the zone order ZP-03 showed, no new calls (D-055).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.zone_order power --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_order read  --root ROOT --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp04-r313``). Each command refuses a second run;
``read`` refuses without ``power``'s file (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-04 of ``docs/todo-09-corpus.md`` (D-034, D-055). Labels and sequences are ZP-03's,
rebuilt by ``experiments.zone_role``'s own functions (``build_sections``; ``merge_runs``'s rule) from the inputs record
``zone_context`` hash-checks; the rebuilt sequence file must equal ZP-03's ``part_o_sequences.json`` byte for byte
(sha256 pinned) and ZP-03's ``count.json`` is hash-checked. ZP-03's modules are reused unchanged.

Points the row leaves silent, fixed here before any figure, deciding nothing beyond the row:
- one ``default_rng(20261208)`` per kind, created afresh for each kind, draws the 2,000 x n document index matrix
  (documents in sorted document-id order); every figure is a ratio of document sums over the drawn documents; a
  resample whose denominator is 0 is left out of the percentiles and counted;
- ``power``: one ``default_rng(20261209)`` per kind, used for every set's zones and then its 500 resamples in turn;
  a merged section of length 1 draws only its first zone;
- ``essays`` (not read by ZP-03) gets no figures; ``other`` paragraphs removed are counted on the unmerged sequences;
- for (3), "fewer than 3 ranked items" sections are counted with, beside, how many of them had 3 or more items before
  ``other`` was removed;
- pattern paths and steps come from the kind's whole sections (no resampling); the flag's held-out model is fitted on
  the kind's other documents' merged sequences with ``other`` kept (``zone_sequences.fit_transition``, add-0.5).

Memory: zone indices and document keys only. Zones are LLM-built (two readers agreed); every figure is
machine-computed; no expert judgment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from experiments import zone_role as zr
from experiments import zone_sequences as zs

ROW = 'ZP-04'
OTHER = 6
RANK = {z: z + 1 for z in range(6)}  # frame 1 ... verdict 6 (zone_sequences.ZONES order is the canonical order)
KINDS_READ = ('engineering', 'social-science')
KINDS_BESIDE = ('biology', 'computing', 'physics', 'top10')
DRAWS, SEED = 2000, 20261208
SETS, SET_DRAWS, POWER_SEED = 200, 500, 20261209
LEVEL, BESIDE_LEVEL = 100.0 * (1 - 0.05 / 2), 95.0
KEY, KEY95 = zs.ci_key(LEVEL), zs.ci_key(BESIDE_LEVEL)
POWER_BAR = 0.8
THRESHOLDS = (0.05, 0.10, 0.20)
EXPECT = {'labels': 1622, 'sections': 330, 'paragraphs': {'engineering': 395, 'social-science': 262}}
COUNT_SHA256 = 'bd07f7513abe453decebf47d160b5628fbc979ffc3a8b61ce6e6d0db1b19e5a1'
SEQUENCES_SHA256 = 'f00d794dfce61408cce293ec0982afa3506291fa41c1c50daf3aadacd459be68'
WORDING = ('This paragraph reads as <zone> after <zone>; that order is uncommon in <kind> papers here '
           '(machine-read zones; no person has judged them; a draft, its false-flag rate unknown).')
LIMITS = [
    "ZP-03's hold: LLM-built labels agreed by two readers, only the agreed paragraphs used (broken sequences), few "
    'documents, percentile intervals narrower than nominal, one draw',
    'same documents as ZP-03 and chosen for having shown order there, so every interval is optimistic (winner\'s '
    'curse); no new data',
    'power is fitted on the same sections, so it is overstated, and a "no forward order" reading with power 0.8 or '
    'more is rare by construction; tau is not in the power',
    'the flag is a draft: with add-0.5 smoothing p is a rate under the model, not a judged rarity; its false-flag '
    'rate is not known; it asserts nothing for kinds with no reading',
    'no expert judgment']


def sha256(path) -> str:
    return zs.sha256(path)


_json = zr._json


def _progress(msg):
    print(f'[zone_order {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


# --- sequences ------------------------------------------------------------------------------------------------------

def merge(z) -> list:
    """``zone_role.merge_runs``'s rule on one sequence."""
    z = list(z)
    return zr.merge_runs([{'agreed': {'zones': z}}])[0]['agreed']['zones'] if z else []


def ranked_items(z, merged: bool) -> list:
    """Unmerged: the paragraphs with ``other`` removed. Merged: runs merged, ``other`` removed, merged again."""
    if not merged:
        return [x for x in z if x != OTHER]
    return merge([x for x in merge(z) if x != OTHER])


def forward_steps(z, merged: bool) -> tuple:
    """(steps to a higher rank, steps between two different ranked zones)."""
    r = ranked_items(z, merged)
    diff = [(a, b) for a, b in zip(r, r[1:]) if a != b]
    return sum(RANK[b] > RANK[a] for a, b in diff), len(diff)


def tau_b(ranks) -> tuple:
    """Kendall's tau-b of rank against order (order never tied): (tau, rank-untied pairs); (None, 0) if none."""
    n = len(ranks)
    c = d = 0
    for i in range(n):
        for j in range(i + 1, n):
            c += ranks[j] > ranks[i]
            d += ranks[j] < ranks[i]
    w = c + d
    if w == 0:
        return None, 0
    return (c - d) / np.sqrt(n * (n - 1) / 2 * w), w


def transitions(secs) -> dict:
    out = {}
    for name, f in (('unmerged', list), ('merged', merge)):
        c = np.zeros((7, 7), int)
        for s in secs:
            z = f(s['zones'])
            for a, b in zip(z, z[1:]):
                c[a, b] += 1
        rows = c.sum(1, keepdims=True)
        out[name] = {'counts': c.tolist(),
                     'shares': [[(float(v) / rows[i, 0]) if rows[i, 0] else None for v in c[i]] for i in range(7)]}
    return out


def kind_counts(secs) -> dict:
    return {'documents': len({s['doc'] for s in secs}), 'sections': len(secs),
            'paragraphs': sum(len(s['zones']) for s in secs),
            'other_removed': sum(x == OTHER for s in secs for x in s['zones'])}


# --- per-document sums and figures ----------------------------------------------------------------------------------

def doc_sums(held, train) -> dict:
    """One held-out document's sums; models fitted on ``train`` only (the kind's other documents)."""
    d = {'doc': held[0]['doc'], 'fwd': 0, 'steps': 0, 'fwd_u': 0, 'steps_u': 0}
    for m in ('u', 'm'):
        d.update({f'tau_{m}_num': 0.0, f'w_{m}': 0, f'tau_{m}_fewer_than_3': 0, f'tau_{m}_fewer_had_3': 0,
                  f'tau_{m}_no_untied': 0, f'tau_{m}_sections': 0, f'gain_{m}': 0.0, f'n_{m}': 0})
    for s in held:
        f, n = forward_steps(s['zones'], True)
        d['fwd'] += f
        d['steps'] += n
        f, n = forward_steps(s['zones'], False)
        d['fwd_u'] += f
        d['steps_u'] += n
        for m, merged in (('u', False), ('m', True)):
            r = ranked_items(s['zones'], merged)
            before = s['zones'] if not merged else merge(s['zones'])
            if len(r) < 3:
                d[f'tau_{m}_fewer_than_3'] += 1
                d[f'tau_{m}_fewer_had_3'] += len(before) >= 3
                continue
            t, w = tau_b([RANK[x] for x in r])
            if w == 0:
                d[f'tau_{m}_no_untied'] += 1
                continue
            d[f'tau_{m}_num'] += t * w
            d[f'w_{m}'] += w
            d[f'tau_{m}_sections'] += 1
    for m, f in (('u', list), ('m', merge)):
        tr = [[zs.ZONES[x] for x in f(s['zones'])] for s in train]
        trans, uni = zs.fit_transition(tr), zs.fit_unigram(tr)
        for s in held:
            seq = [zs.ZONES[x] for x in f(s['zones'])]
            d[f'gain_{m}'] += float(np.sum(zs.score_transition(trans, seq) - zs.score_unigram(uni, seq)))
            d[f'n_{m}'] += len(seq)
    return d


def held_out(secs) -> list:
    docs = sorted({s['doc'] for s in secs})
    return [doc_sums([s for s in secs if s['doc'] == d], [s for s in secs if s['doc'] != d]) for d in docs]


FIGS = {'forward_share': ('fwd', 'steps'), 'forward_share_unmerged': ('fwd_u', 'steps_u'),
        'tau_unmerged': ('tau_u_num', 'w_u'), 'tau_merged': ('tau_m_num', 'w_m'),
        'gain_unmerged': ('gain_u', 'n_u'), 'gain_merged': ('gain_m', 'n_m')}


def resample_index(n_docs, draws, seed):
    return np.random.default_rng(seed).integers(0, n_docs, size=(draws, n_docs))


def _interval(num, den, idx, levels) -> dict:
    sn, sd = num[idx].sum(1), den[idx].sum(1)
    ok = sd > 0
    vals = sn[ok] / sd[ok]
    out = {'point': float(num.sum() / den.sum()) if den.sum() > 0 else None, 'resamples_left_out': int((~ok).sum())}
    for lv in levels:
        tail = (100.0 - lv) / 2
        out[zs.ci_key(lv)] = ([float(x) for x in np.percentile(vals, [tail, 100.0 - tail])] if len(vals) else None)
    return out


def kind_figures(secs, draws=DRAWS, seed=SEED, levels=(LEVEL, BESIDE_LEVEL)) -> dict:
    docs = held_out(secs)
    idx = resample_index(len(docs), draws, seed)
    out = {}
    for name, (a, b) in FIGS.items():
        out[name] = _interval(np.array([d[a] for d in docs], float), np.array([d[b] for d in docs], float), idx,
                              levels)
    out['sections_counted'] = {k: int(sum(d[k] for d in docs)) for k in docs[0] if k.startswith('tau_')
                               and not k.endswith('_num')}
    out['steps'] = int(sum(d['steps'] for d in docs))
    out['documents'] = len(docs)
    return out


def over(ci, x) -> bool:
    return ci is not None and ci[0] > x


def reading(kind, fig, pw) -> str:
    if over(fig['forward_share'][KEY], 0.5) and over(fig['tau_merged'][KEY], 0.0):
        return f'order runs forward within {kind}'
    if over(fig['tau_unmerged'][KEY], 0.0):
        return f'order is persistence only within {kind}'
    if pw < POWER_BAR:
        return f'cannot tell at this size within {kind}'
    return f'no forward order within {kind}'


# --- power ----------------------------------------------------------------------------------------------------------

def fit_merged(secs) -> np.ndarray:
    return zs.fit_transition([[zs.ZONES[x] for x in merge(s['zones'])] for s in secs])


def simulate(secs, model, rng) -> list:
    out = []
    for s in secs:
        n = len(merge(s['zones']))
        z = [int(rng.choice(7, p=model[0]))]
        while len(z) < n:
            x = int(rng.choice(7, p=model[z[-1] + 1]))
            if x != z[-1]:
                z.append(x)
        out.append({'doc': s['doc'], 'kind': s['kind'], 'zones': z})
    return out


def _forward_sums(secs):
    docs = sorted({s['doc'] for s in secs})
    num, den = np.zeros(len(docs)), np.zeros(len(docs))
    for s in secs:
        f, n = forward_steps(s['zones'], True)
        num[docs.index(s['doc'])] += f
        den[docs.index(s['doc'])] += n
    return num, den


def kind_power(secs, sets=SETS, draws=SET_DRAWS, seed=POWER_SEED) -> float:
    model = fit_merged(secs)
    rng = np.random.default_rng(seed)
    n_docs = len({s['doc'] for s in secs})
    ok = 0
    for _ in range(sets):
        sim = simulate(secs, model, rng)
        num, den = _forward_sums(sim)
        idx = rng.integers(0, n_docs, size=(draws, n_docs))
        ok += over(_interval(num, den, idx, (LEVEL,))[KEY], 0.5)
    return ok / sets


# --- pattern and flag -----------------------------------------------------------------------------------------------

def pattern(secs) -> dict:
    """Five most frequent merged ranked paths (sections of 3 or more items; ties by earlier first occurrence, sections
    in document-id order) and merged steps with row share 0.3 or more."""
    order = sorted(range(len(secs)), key=lambda i: (secs[i]['doc'], i))
    first, cnt = {}, {}
    for pos, i in enumerate(order):
        r = tuple(ranked_items(secs[i]['zones'], True))
        if len(r) >= 3:
            first.setdefault(r, pos)
            cnt[r] = cnt.get(r, 0) + 1
    top = sorted(cnt, key=lambda r: (-cnt[r], first[r]))[:5]
    t = transitions(secs)['merged']
    steps = [{'from': zs.ZONES[a], 'to': zs.ZONES[b], 'count': t['counts'][a][b], 'row_total': sum(t['counts'][a])}
             for a in range(7) for b in range(7) if sum(t['counts'][a]) and t['shares'][a][b] >= 0.3]
    return {'paths': [{'path': [zs.ZONES[x] for x in r], 'sections': cnt[r]} for r in top],
            'paths_considered': sum(cnt.values()), 'steps_row_share_0.3': steps}


def flag_steps(sec, model) -> list:
    z = merge(sec['zones'])
    out = []
    for a, b in zip(z, z[1:]):
        ranked = a != OTHER and b != OTHER
        out.append({'a': a, 'b': b, 'p': float(model[a + 1, b]), 'in_removed': ranked})
    return out


def flag_counts(steps) -> dict:
    out = {'tested': len(steps)}
    for th in THRESHOLDS:
        f = [s for s in steps if s['p'] < th]
        out[f'p<{th:g}'] = {
            'flagged': len(f),
            'rank_backward': sum(s['in_removed'] and s['a'] != OTHER and s['b'] != OTHER and RANK[s['b']] < RANK[s['a']]
                                 for s in f),
            'to_or_from_other': sum(s['a'] == OTHER or s['b'] == OTHER for s in f)}
    return out


def kind_flags(secs) -> dict:
    steps = []
    for d in sorted({s['doc'] for s in secs}):
        model = fit_merged([s for s in secs if s['doc'] != d])
        for s in secs:
            if s['doc'] == d:
                steps += flag_steps(s, model)
    return flag_counts(steps)


# --- real data ------------------------------------------------------------------------------------------------------

def check_rebuilt(labels, sections, paragraphs):
    if labels != EXPECT['labels'] or sections != EXPECT['sections'] or paragraphs != EXPECT['paragraphs']:
        raise SystemExit(f'stopped: rebuilt {labels} labels, {sections} sections, paragraphs {paragraphs}; '
                         f'not ZP-03\'s {EXPECT}')


def _real_data(root, out):
    """ZP-03's sections rebuilt as ``zone_role._real_data`` builds them (its label part only)."""
    from experiments import moves_zones as mz
    from experiments import zone_context as zc
    from experiments import zone_probe as zp
    root, out = Path(root), Path(out)
    zp03 = out.parent / 'zp03-r313'
    if sha256(zp03 / 'count.json') != COUNT_SHA256:
        raise SystemExit('stopped: ZP-03 count.json sha256 differs from the pin')
    if sha256(zp03 / 'part_o_sequences.json') != SEQUENCES_SHA256:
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
    payload = zr._sequences_payload(sections)
    text = json.dumps(_json(payload), indent=1) + '\n'
    import hashlib
    if hashlib.sha256(text.encode('utf-8')).hexdigest() != SEQUENCES_SHA256:
        raise SystemExit('stopped: rebuilt sequences differ from ZP-03\'s part_o_sequences.json')
    secs_out = [{'doc': s['doc_key'], 'kind': s['area'], 'zones': [zs.ZONES.index(z) for z in s['agreed']['zones']]}
                for s in sections]
    check_rebuilt(len(agreed), len(secs_out),
                  {k: sum(len(s['zones']) for s in secs_out if s['kind'] == k) for k in KINDS_READ})
    return {'sections': secs_out, 'labels': len(agreed), 'count_sha256': COUNT_SHA256,
            'sequences_sha256': SEQUENCES_SHA256,
            'inputs_sha256': {k: v['sha256'] for k, v in record['inputs'].items() if isinstance(v, dict)}}


def _of(secs, kind):
    return [s for s in secs if s['kind'] == kind]


def _code() -> dict:
    return {Path(m.__file__).name: sha256(m.__file__) for m in (sys.modules[__name__], zr, zs)}


# --- commands -------------------------------------------------------------------------------------------------------

def power_cmd(out, root=None, data=None, sets=SETS, draws=SET_DRAWS) -> dict:
    out = Path(out)
    if (out / 'power.json').exists():
        raise SystemExit('refused: power has run; once only')
    t0 = time.time()
    data = data or _real_data(root, out)
    res = {'row': ROW, 'command': 'power', 'power': {},
           'settings': {'sets': sets, 'resamples': draws, 'seed': POWER_SEED, 'level': LEVEL, 'bar': POWER_BAR,
                        'smoothing': zs.ALPHA}}
    for k in KINDS_READ:
        res['power'][k] = kind_power(_of(data['sections'], k), sets, draws)
        _progress(f'power {k}: {res["power"][k]}')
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
    secs = data['sections']
    kinds = {}
    for k in KINDS_READ + KINDS_BESIDE:
        ks = _of(secs, k)
        if not ks:
            continue
        fig = kind_figures(ks, draws) if k in KINDS_READ else kind_figures(ks, draws, levels=(BESIDE_LEVEL,))
        kinds[k] = {'counts': kind_counts(ks), 'transitions': transitions(ks), 'figures': fig}
        if k in KINDS_READ:
            kinds[k].update({'power': pw['power'][k], 'reading': reading(k, fig, pw['power'][k]),
                             'pattern': pattern(ks), 'flag': kind_flags(ks)})
    results = {'row': ROW, 'decision': 'D-055', 'command': 'read',
               'built_by': 'LLM-built zones agreed by two readers; machine-computed figures; no expert judgment',
               'readings': {k: kinds[k]['reading'] for k in KINDS_READ if k in kinds},
               'kinds': kinds, 'flag_wording_draft': WORDING, 'limits': LIMITS,
               'power_sha256': sha256(out / 'power.json'),
               'zp03': {'count_sha256': data.get('count_sha256'), 'sequences_sha256': data.get('sequences_sha256'),
                        'labels': data.get('labels')},
               'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
               'settings': {'resamples': draws, 'seed': SEED, 'level': LEVEL, 'beside_level': BESIDE_LEVEL,
                            'smoothing': zs.ALPHA, 'thresholds': list(THRESHOLDS)},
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
    else:
        res = read_cmd(a.out, a.root)
        res = {'readings': res['readings'], 'results_sha256': sha256(Path(a.out) / 'results.json')}
    print(json.dumps(_json(res), indent=1))


if __name__ == '__main__':
    main()
