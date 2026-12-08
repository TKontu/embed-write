"""ZP-08: is the flag's AUC above what independent zones give, kind by kind (D-056).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.zone_flag_null power --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_flag_null read  --root ROOT --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp08-r313``). Each command refuses a second run;
``read`` refuses without ``power``'s file (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-08 of ``docs/todo-09-corpus.md`` (D-034, D-056). Labels and sequences are
``zone_flag._real_data`` unchanged, then ``zone_flag_kinds.check_counts``; all sections kept (text order, D-057).
``zone_flag``'s functions are reused unchanged (``ordered``, ``folds``, ``_simulate``, ``items``, ``auc``, ``fit``,
``kind_figures``).

Readings of the row's wording, deciding nothing beyond it: K is the kind's name (it keys ``kinds[K]``), c its index;
a power set's p is (1 + the number of that kind's null AUCs >= the set's AUC) / (nulls + 1); a power-set AUC that is
not a number also stops the run.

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
from experiments import zone_order as zo
from experiments import zone_role as zr
from experiments import zone_sequences as zs

ROW = 'ZP-08'
KINDS = ('engineering', 'social-science', 'biology', 'computing', 'physics', 'top10')
INDEX = {k: c for c, k in enumerate(KINDS)}
NULLS, SETS = 2000, 200
NULL_BASE, POWER_BASE, STEP = 31000003, 32000003, 100000
LEVEL = 0.05 / 6
POWER_BAR = 0.8
QUANTILES = (0.95, 0.99, 1 - 0.05 / 6)
ZP05_SHA256 = '720ee4981dd094d98ac1b33b6c04638883de39f1f09537f3893f90ff0a26bc89'
ZP07_SHA256 = '01df6ece1737b075ad3f073382f5570bd6677ee92531c64701d3a01a5c588ed2'
TOL = 1e-9
BUILT_BY = 'LLM-built labels agreed by two readers; no expert judgment; machine-computed figures'
LIMITS = [
    "the null keeps each kind's section sizes and zone frequencies and removes all dependence between neighbours, so "
    '"above" means the model uses some sequential dependence, not the order ZP-04 described',
    "the null is independent zones at the kind's pooled frequencies, not zones shuffled within each real section, so a "
    'kind whose sections differ in composition may read "above" for that reason and not for order, and the '
    'false-positive rate holds by construction for this null only',
    "the null's mean is reported beside; a mean over 0.52 or under 0.48 is stated with the reading",
    'machine-moved paragraphs, not real misplacements',
    'six tests at 0.05/6',
    'p cannot be under 1/2,001',
    'power is overstated (the model is fitted on the same sections) and estimated from 200 sets, so a power within '
    '0.06 of 0.8 is stated as not settled',
    'the bars were set with the observed AUCs in view',
    'LLM-built labels agreed by two readers, no expert judgment, one draw']

sha256 = zs.sha256
_json = zr._json


def _progress(msg):
    print(f'[zone_flag_null {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


def seed(base, c, s) -> int:
    return base + STEP * c + s


def _prep(secs):
    secs = [s for s in zf.ordered(secs) if len(s['zones']) >= 2]
    _docs, fold = zf.folds(secs)
    return secs, fold


def _aucs(secs, fold, base, c, n, **kw) -> list:
    out = []
    for s in range(n):
        rng = np.random.default_rng(seed(base, c, s))
        sim = zf._simulate(secs, rng, **kw)
        it = zf.items(sim, fold, rng)
        a = zf.auc(it['native_score'], it['plant_score'])
        if not np.isfinite(a):
            raise SystemExit(f'stopped: a simulated AUC is not a number (kind {c}, set {s})')
        out.append(a)
    return out


def null_aucs(secs, c, n=NULLS) -> list:
    secs, fold = _prep(secs)
    cnt = np.bincount([x for s in secs for x in s['zones']], minlength=7).astype(float)
    return _aucs(secs, fold, NULL_BASE, c, n, shares=cnt / cnt.sum())


def power_aucs(secs, c, n=SETS) -> list:
    secs, fold = _prep(secs)
    return _aucs(secs, fold, POWER_BASE, c, n, model=zf.fit(secs))


def p_value(null, obs) -> float:
    return (1 + sum(float(x) >= float(obs) for x in null)) / (len(null) + 1)


def reading(kind, p, power) -> str:
    if p <= LEVEL:
        return f"the flag's AUC in {kind} is above independent zones"
    if power < POWER_BAR:
        return f'cannot tell at this size in {kind}'
    return f"the flag's AUC in {kind} is not above independent zones"


def summary(readings) -> str:
    above = [k for k in KINDS if readings[k].endswith(' is above independent zones')]
    cannot = [k for k in KINDS if readings[k].startswith('cannot tell')]
    out = f'above independent zones in {len(above)} of 6 kinds ({", ".join(above) or "none"})'
    return out + (f'; cannot tell: ({", ".join(cannot)})' if cannot else '')


def notes(kd) -> list:
    """The limits the row asks to state with a kind's reading, when they occur."""
    out = []
    m = kd['beside']['null_mean']
    if m > 0.52 or m < 0.48:
        out.append(f'null mean {m:.4f} is outside 0.48 to 0.52')
    if abs(kd['power'] - POWER_BAR) <= 0.06:
        out.append(f'power {kd["power"]:.3f} is within 0.06 of 0.8: not settled')
    return out


# --- real data ------------------------------------------------------------------------------------------------------

def _real_data(root, out):
    base = zf._real_data(root, out)  # ZP-05's hash checks and stops
    zk.check_counts(base['sections'])  # ZP-07's four counts; all sections kept
    return base


def _of(secs, kind):
    return [s for s in secs if s['kind'] == kind]


def _code() -> dict:
    return {Path(m.__file__).name: sha256(m.__file__) for m in (sys.modules[__name__], zf, zk, zo, zr, zs)}


def stored_files(root) -> dict:
    root = Path(root)
    return {'zp05': (zk.zp05_file(root), ZP05_SHA256),
            'zp07': (root / 'moves' / 'zp07-r313' / 'results.json', ZP07_SHA256)}


def _settings(nulls, sets) -> dict:
    return {'null_seed_base': NULL_BASE, 'power_seed_base': POWER_BASE, 'seed_step': STEP, 'nulls': nulls,
            'sets': sets, 'level': LEVEL, 'power_bar': POWER_BAR, 'kind_index': INDEX}


# --- commands -------------------------------------------------------------------------------------------------------

def power_cmd(out, root=None, data=None, nulls=NULLS, sets=SETS) -> dict:
    out = Path(out)
    if (out / 'power.json').exists():
        raise SystemExit('refused: power has run; once only')
    t0 = time.time()
    data = data or _real_data(root, out)
    res = {'row': ROW, 'command': 'power', 'settings': _settings(nulls, sets), 'kinds': {}}
    for k in KINDS:
        t1 = time.time()
        secs = _of(data['sections'], k)
        null = null_aucs(secs, INDEX[k], nulls)
        pa = power_aucs(secs, INDEX[k], sets)
        ps = [p_value(null, a) for a in pa]
        res['kinds'][k] = {'kind_index': INDEX[k], 'null': null, 'power_aucs': pa, 'power_p': ps,
                           'power': sum(p <= LEVEL for p in ps) / sets, 'seconds': round(time.time() - t1, 1)}
        _progress(f'power {k} done')
    res['code_sha256'] = _code()
    res['seconds'] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    zr._write(out, 'power.json', res)
    return res


def read_cmd(out, root=None, data=None, stored=None, nulls=NULLS, sets=SETS, draws=zf.DRAWS) -> dict:
    out = Path(out)
    if not (out / 'power.json').exists():
        raise SystemExit('refused: power has not written power.json')
    if (out / 'results.json').exists():
        raise SystemExit('refused: read has run; once only')
    t0 = time.time()
    pw = json.loads((out / 'power.json').read_text(encoding='utf-8'))
    want = json.loads(json.dumps(_json(_settings(nulls, sets))))
    if pw.get('settings') != want or set(pw.get('kinds', {})) != set(KINDS) \
            or any(len(pw['kinds'][k]['null']) != nulls for k in KINDS):
        raise SystemExit("stopped: power.json does not hold this row's settings and null counts")
    stored = stored or stored_files(root)
    files = {}
    for name, (path, digest) in stored.items():
        if sha256(path) != digest:
            raise SystemExit(f"stopped: {name}'s results.json sha256 differs from the pin")
        files[name] = json.loads(Path(path).read_text(encoding='utf-8'))['kinds']
    data = data or _real_data(root, out)
    kinds = {}
    for k in KINDS:
        src = 'zp05' if INDEX[k] < 2 else 'zp07'
        ref = files[src][k]
        fig = zf.kind_figures(_of(data['sections'], k), draws)
        obs = fig['auc']['point']
        if not abs(obs - ref['auc']['point']) <= TOL:
            raise SystemExit(f'stopped: the observed AUC of {k} differs from the stored one')
        null = pw['kinds'][k]['null']
        p, power = p_value(null, obs), pw['kinds'][k]['power']
        beside = {'null_mean': float(np.mean(null)), 'null_sd': float(np.std(null)),
                  'null_quantiles': {f'q{q:g}': float(np.quantile(null, q)) for q in QUANTILES},
                  'p_at_0.05': p <= 0.05}
        kd = {'kind_index': INDEX[k], 'observed_auc': obs, 'p': p, 'power': power,
              'reading': reading(k, p, power), 'beside': beside, 'stored_from': src,
              'stored_reading': ref['reading'], 'stored_independent_rate': ref['independent_rate'],
              'counts': fig['counts']}
        kd['stated'] = notes(kd)
        kinds[k] = kd
    readings = {k: kinds[k]['reading'] for k in KINDS}
    results = {'row': ROW, 'decision': 'D-056', 'command': 'read', 'built_by': BUILT_BY,
               'readings': readings, 'summary': summary(readings), 'kinds': kinds, 'limits': LIMITS,
               'power_sha256': sha256(out / 'power.json'),
               'stored_sha256': {name: d for name, (_p, d) in stored.items()},
               'zp03': {'count_sha256': data.get('count_sha256'), 'sequences_sha256': data.get('sequences_sha256'),
                        'labels': data.get('labels')},
               'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
               'settings': dict(_settings(nulls, sets), resamples=draws, quantiles=list(QUANTILES), tolerance=TOL),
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
