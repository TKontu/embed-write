"""ZP-09: does the zone model find where a paragraph was removed, kind by kind (D-056).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.zone_gap power --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_gap read  --root ROOT --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp09-r313``). Each command refuses a second run;
``read`` refuses without ``power``'s file (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-09 of ``docs/todo-09-corpus.md`` (D-034, D-056). Labels and sequences are
``zone_flag_null._real_data`` unchanged; all sections kept (text order, D-057). ``zone_flag``'s and
``zone_flag_null``'s functions are reused unchanged (``ordered``, ``folds``, ``fit``, ``fold_models``, ``auc``,
``_simulate``, ``_prep``, ``_of``, ``p_value``).

Readings of the row's wording by the planner (no criterion changes): K is the kind's name, c its index
(``zone_flag_null.INDEX``); "the 7 zones x" are columns 0 to 6 of m; a section's fold is ``fold[s['doc']]``.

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

from experiments import zone_flag as zf
from experiments import zone_flag_kinds as zk
from experiments import zone_flag_null as zn
from experiments import zone_order as zo
from experiments import zone_role as zr
from experiments import zone_sequences as zs

ROW = 'ZP-09'
KINDS = zn.KINDS
INDEX = zn.INDEX
NULLS, SETS, SHUFFLES = 2000, 200, 399
NULL_BASE, POWER_BASE, SHUFFLE_BASE, STEP, MULT = 41000003, 42000003, 43000003, 100000, 400
LEVEL = 0.05 / 6
POWER_BAR = 0.8
QUANTILES = (0.95, 0.99, 1 - 0.05 / 6)
NATIVE_Q = 0.95
ZP08_SHA256 = 'b2c7902298da56b3b243c40ae63651202a7a3b2628570c2a5feaee698da22a39'
TOL = 1e-9
BUILT_BY = 'LLM-built labels agreed by two readers; no expert judgment; machine-computed figures'
LIMITS = [
    'machine-removed paragraphs, not real omissions, and a real section may itself lack a paragraph among its natives',
    'only inner paragraphs are removed, so a missing opening or closing paragraph is not tested',
    'the score sees only the two zones around the place and one unseen paragraph',
    "the null keeps every section's own zones and size and removes only their order within the section, so "
    '"finds" means the model uses the order of zones within sections, in any form, not the order ZP-04 described',
    'in a null set the fold models are fitted on shuffled sections',
    "the null's mean is reported beside; a mean over 0.52 or under 0.48 is stated with the reading",
    'six tests at 0.05/6',
    'p cannot be under 1/2,001',
    "power is overstated (the model is fitted on the same sections; ZP-08's audit found a device of this kind, a "
    'model fitted on the sections that then generates them, reading 0.09 to 0.33 on data with no dependence), is of '
    'a 399-shuffle test and is estimated from 200 sets, so a power within 0.06 of 0.8 is stated as not settled and '
    'no power figure is a detection probability',
    'a significant AUC may still be too low for a usable flag (the AUC and the two shares are beside)',
    "a section's plants and natives share neighbours and are not independent, which the shuffle test allows for",
    "the bars were set with ZP-05's to ZP-08's figures in view",
    'LLM-built labels agreed by two readers, no expert judgment, one corpus']

sha256 = zs.sha256
_json = zr._json


def _progress(msg):
    print(f'[zone_gap {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


def null_seed(c, s) -> int:
    return NULL_BASE + STEP * c + s


def power_seed(c, s) -> int:
    return POWER_BASE + STEP * c + s


def shuffle_seed(c, s, t) -> int:
    return SHUFFLE_BASE + STEP * c + MULT * s + t


def gap(m, a, b) -> float:
    """log2(sum_x m[a+1, x] m[x+1, b]) - log2(m[a+1, b]); the start row (row 0) is never used."""
    return float(np.log2(sum(float(m[a + 1, x]) * float(m[x + 1, b]) for x in range(7))) - np.log2(m[a + 1, b]))


def gap_items(secs, fold) -> dict:
    models = zf.fold_models(secs, fold)
    tables = {}

    def g(f, a, b):
        key = (f, a, b)
        if key not in tables:
            tables[key] = gap(models[f], a, b)
        return tables[key]
    nat, pla, same, docs, n_secs = [], [], [], set(), 0
    for s in zf.ordered(secs):
        z = s['zones']
        if len(z) < 3:
            continue
        f = fold[s['doc']]
        n_secs += 1
        docs.add(s['doc'])
        nat += [g(f, z[i - 1], z[i]) for i in range(1, len(z))]
        pla += [g(f, z[i - 1], z[i + 1]) for i in range(1, len(z) - 1)]
        same += [z[i - 1] == z[i] == z[i + 1] for i in range(1, len(z) - 1)]
    return {'native_score': nat, 'plant_score': pla, 'plant_same': same,
            'counts': {'sections': n_secs, 'documents': len(docs), 'natives': len(nat), 'plants': len(pla),
                       'same_zone_plants': int(sum(same))}}


def _checked(a, what) -> float:
    if not np.isfinite(a):
        raise SystemExit(f'stopped: an AUC is not a number ({what})')
    return float(a)


def item_auc(secs, fold) -> float:
    it = gap_items(secs, fold)
    return _checked(zf.auc(it['native_score'], it['plant_score']), 'gap items')


def shuffle(secs, rng) -> list:
    return [dict(x, zones=[int(x['zones'][k]) for k in rng.permutation(len(x['zones']))]) for x in secs]


def null_aucs(secs, fold, c, n=NULLS) -> list:
    return [item_auc(shuffle(secs, np.random.default_rng(null_seed(c, s))), fold) for s in range(n)]


def own_p(sim, fold, a, seeds) -> float:
    """p of AUC ``a`` against the AUCs of ``sim`` shuffled once per seed: (1 + count >= a) / (len(seeds) + 1)."""
    return zn.p_value([item_auc(shuffle(sim, np.random.default_rng(t)), fold) for t in seeds], a)


def power_sets(secs, fold, c, n=SETS, shuffles=SHUFFLES) -> dict:
    model = zf.fit(secs)
    aucs, ps = [], []
    for s in range(n):
        sim = zf._simulate(secs, np.random.default_rng(power_seed(c, s)), model=model)
        a = item_auc(sim, fold)
        aucs.append(a)
        ps.append(own_p(sim, fold, a, [shuffle_seed(c, s, t) for t in range(shuffles)]))
    return {'aucs': aucs, 'p': ps, 'power': sum(p <= LEVEL for p in ps) / n}


def reading(kind, p, power) -> str:
    if p <= LEVEL:
        return f'the gap score in {kind} finds a removed paragraph above shuffled order'
    if power < POWER_BAR:
        return f'cannot tell at this size in {kind}'
    return f'the gap score in {kind} does not find a removed paragraph above shuffled order'


def summary(readings) -> str:
    finds = [k for k in KINDS if readings[k].endswith(' finds a removed paragraph above shuffled order')]
    cannot = [k for k in KINDS if readings[k].startswith('cannot tell')]
    out = f'finds a removed paragraph in {len(finds)} of 6 kinds ({", ".join(finds) or "none"})'
    return out + (f'; cannot tell: ({", ".join(cannot)})' if cannot else '')


def beside(it, null, p) -> dict:
    nat = np.asarray(it['native_score'], float)
    pla = np.asarray(it['plant_score'], float)
    keep = ~np.asarray(it['plant_same'], bool)
    q = float(np.quantile(nat, NATIVE_Q))
    return {'null_mean': float(np.mean(null)), 'null_sd': float(np.std(null)),
            'null_quantiles': {f'q{x:g}': float(np.quantile(null, x)) for x in QUANTILES},
            'p_at_0.05': p <= 0.05, 'counts': dict(it['counts']),
            'same_zone_plants': int((~keep).sum()),
            'auc_without_same_zone': _checked(zf.auc(nat, pla[keep]), 'without same-zone plants'),
            'q_native_0.95': q, 'plant_share_above_q': float((pla > q).mean()),
            'native_share_above_q': float((nat > q).mean())}


def notes(kd) -> list:
    """The limits the row asks to state with a kind's reading, when they occur."""
    out = []
    m = kd['beside']['null_mean']
    if m > 0.52 or m < 0.48:
        out.append(f'null mean {m:.4f} is outside 0.48 to 0.52')
    if abs(kd['power'] - POWER_BAR) <= 0.06:
        out.append(f'power {kd["power"]:.3f} is within 0.06 of 0.8: not settled')
    return out


# --- commands -------------------------------------------------------------------------------------------------------

def _code() -> dict:
    return {Path(m.__file__).name: sha256(m.__file__) for m in (sys.modules[__name__], zn, zf, zk, zo, zr, zs)}


def zp08_file(root):
    return (Path(root) / 'moves' / 'zp08-r313' / 'results.json', ZP08_SHA256)


def _settings(nulls, sets, shuffles) -> dict:
    return {'null_seed_base': NULL_BASE, 'power_seed_base': POWER_BASE, 'shuffle_seed_base': SHUFFLE_BASE,
            'seed_step': STEP, 'set_multiplier': MULT, 'nulls': nulls, 'sets': sets, 'shuffles': shuffles,
            'level': LEVEL, 'power_bar': POWER_BAR, 'kind_index': INDEX}


def power_cmd(out, root=None, data=None, nulls=NULLS, sets=SETS, shuffles=SHUFFLES) -> dict:
    out = Path(out)
    if (out / 'power.json').exists():
        raise SystemExit('refused: power has run; once only')
    t0 = time.time()
    data = data or zn._real_data(root, out)
    res = {'row': ROW, 'command': 'power', 'settings': _settings(nulls, sets, shuffles), 'kinds': {}}
    for k in KINDS:
        t1 = time.time()
        c = INDEX[k]
        secs, fold = zn._prep(zn._of(data['sections'], k))
        obs = item_auc(secs, fold)
        null = null_aucs(secs, fold, c, nulls)
        _progress(f'{k}: observed and {nulls} nulls done')
        pw = power_sets(secs, fold, c, sets, shuffles)
        res['kinds'][k] = {'kind_index': c, 'observed_auc': obs, 'null': null, 'power_aucs': pw['aucs'],
                           'power_p': pw['p'], 'power': pw['power'], 'seconds': round(time.time() - t1, 1)}
        _progress(f'{k}: power {pw["power"]:.3f} done ({time.time() - t1:.0f} s)')
    res['code_sha256'] = _code()
    res['seconds'] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    zr._write(out, 'power.json', res)
    return res


def read_cmd(out, root=None, data=None, zp08=None, nulls=NULLS, sets=SETS, shuffles=SHUFFLES) -> dict:
    out = Path(out)
    if not (out / 'power.json').exists():
        raise SystemExit('refused: power has not written power.json')
    if (out / 'results.json').exists():
        raise SystemExit('refused: read has run; once only')
    t0 = time.time()
    pw = json.loads((out / 'power.json').read_text(encoding='utf-8'))
    want = json.loads(json.dumps(_json(_settings(nulls, sets, shuffles))))
    if pw.get('settings') != want or set(pw.get('kinds', {})) != set(KINDS) \
            or any(len(pw['kinds'][k]['null']) != nulls or len(pw['kinds'][k]['power_p']) != sets for k in KINDS):
        raise SystemExit("stopped: power.json does not hold this row's settings and null counts")
    path, digest = zp08 or zp08_file(root)
    if sha256(path) != digest:
        raise SystemExit("stopped: ZP-08's results.json sha256 differs from the pin")
    z8 = json.loads(Path(path).read_text(encoding='utf-8'))['kinds']
    data = data or zn._real_data(root, out)
    kinds = {}
    for k in KINDS:
        secs, fold = zn._prep(zn._of(data['sections'], k))
        it = gap_items(secs, fold)
        obs = _checked(zf.auc(it['native_score'], it['plant_score']), f'observed, {k}')
        if not abs(obs - pw['kinds'][k]['observed_auc']) <= TOL:
            raise SystemExit(f"stopped: the observed AUC of {k} differs from power.json's")
        null = pw['kinds'][k]['null']
        p, power = zn.p_value(null, obs), pw['kinds'][k]['power']
        kd = {'kind_index': INDEX[k], 'observed_auc': obs, 'p': p, 'power': power,
              'reading': reading(k, p, power), 'beside': beside(it, null, p),
              'zp08_reading': z8[k]['reading'], 'zp08_p': z8[k]['p']}
        kd['stated'] = notes(kd)
        kinds[k] = kd
    readings = {k: kinds[k]['reading'] for k in KINDS}
    results = {'row': ROW, 'decision': 'D-056', 'command': 'read', 'built_by': BUILT_BY,
               'readings': readings, 'summary': summary(readings), 'kinds': kinds, 'limits': LIMITS,
               'power_sha256': sha256(out / 'power.json'), 'zp08_sha256': digest,
               'zp03': {'count_sha256': data.get('count_sha256'), 'sequences_sha256': data.get('sequences_sha256'),
                        'labels': data.get('labels')},
               'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
               'settings': dict(_settings(nulls, sets, shuffles), quantiles=list(QUANTILES), native_q=NATIVE_Q,
                                tolerance=TOL),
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
        res = {'power_sha256': sha256(Path(a.out) / 'power.json'), 'seconds': res['seconds'],
               'power': {k: v['power'] for k, v in res['kinds'].items()}}
    else:
        res = read_cmd(a.out, a.root)
        res = {'readings': res['readings'], 'summary': res['summary'],
               'results_sha256': sha256(Path(a.out) / 'results.json')}
    print(json.dumps(_json(res), indent=1))


if __name__ == '__main__':
    main()
