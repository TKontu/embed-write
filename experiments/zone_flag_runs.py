"""ZP-11: is the flag's AUC above what the same sections give with their zone runs in shuffled order (D-056).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.zone_flag_runs power --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_flag_runs read  --root ROOT --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp11-r313``). Each command refuses a second run;
``read`` refuses without ``power``'s file (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-11 of ``docs/todo-09-corpus.md`` (D-034, D-056). Labels, sequences and kinds are as
ZP-10 (``zone_flag_null._real_data``, ``_of``, ``_prep``, ``KINDS``, ``INDEX``; text order, D-057). ``zone_flag``'s
and ``zone_flag_null``'s functions and ``zone_flag_shuffle``'s ``_checked``, ``_auc`` and ``beside`` are reused
unchanged.

Readings of the row's wording by the lane, deciding nothing beyond it: K is the kind's name, c its index; the run
beside figures are taken over the kind's sections as ``_prep`` keeps them (sections of 3 or more paragraphs);
ZP-10's sha256 is pinned, stored in ``power.json`` and checked again by ``read``; a missing ZP-10 file stops the
run; the module's note states only a power within 0.06 of 0.8; a kind reading above here and not above shuffled
order in ZP-10 is flagged in ``above_here_not_zp10``.

Memory: zone indices, scores and document keys only. Zones are LLM-built (two readers agreed); every figure is
machine-computed; no expert judgment.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

from experiments import zone_flag as zf
from experiments import zone_flag_kinds as zk
from experiments import zone_flag_null as zn
from experiments import zone_flag_shuffle as zx
from experiments import zone_gap as zg
from experiments import zone_order as zo
from experiments import zone_role as zr
from experiments import zone_sequences as zs

ROW = 'ZP-11'
KINDS = zn.KINDS
INDEX = zn.INDEX
NULLS, SETS, SHUFFLES = 2000, 200, 399
NULL_BASE, POWER_BASE, SHUFFLE_BASE, STEP, MULT = 61000003, 62000003, 63000003, 100000, 400
MAX_DRAWS = 100000
LEVEL = 0.05 / 6
POWER_BAR = 0.8
ZP10_SHA256 = '2fd55e36a0d1a0414d044445782d25423d2fe2ec0846a9051a0f2c62607b505d'
TOL = 1e-9
BUILT_BY = 'LLM-built labels agreed by two readers; no expert judgment; machine-computed figures'
LIMITS = [
    'machine-moved paragraphs, not real misplacements',
    "the null keeps every section's runs, their zones and lengths, and removes only their order, so \"above\" means "
    'the flag uses order between runs in some form, still not necessarily the order ZP-04 described',
    'a section of one run, or with only one order in which no two runs of one zone meet, gives the null no freedom, '
    'so a kind with many such sections has a null close to its observed AUC',
    "the null draws uniformly among the orders of a section's runs in which no two runs of one zone meet, so every "
    'null section has exactly the real runs',
    'this is the exact persistence-only null only when a step to a different zone does not depend on the zone left, '
    'so "above" may also reflect zone frequencies at run starts',
    'a kind not above shuffled order in ZP-10 that reads above here is stated as such',
    'in a null set the fold models are fitted on run-shuffled sections',
    'the null keeps persistence, so its mean is expected above 0.5; it is reported beside and is no warning',
    'six tests at 0.05/6',
    'p cannot be under 1/2,001',
    "power is overstated (model fitted on the same sections; ZP-09's audit passed such a device at 0.055 to 0.485 "
    'with no order), of a 399-shuffle test, from 200 sets, so a power within 0.06 of 0.8 is stated as not settled '
    'and no power figure is a detection probability',
    'one plant draw per set, as ZP-08',
    "the bars were set with ZP-10's figures in view",
    'LLM-built labels agreed by two readers, no expert judgment, one corpus']

sha256 = zs.sha256
_json = zr._json
_checked = zx._checked
_auc = zx._auc
beside = zx.beside


def _progress(msg):
    print(f'[zone_flag_runs {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


def null_seed(c, s) -> int:
    return NULL_BASE + STEP * c + s


def power_seed(c, s) -> int:
    return POWER_BASE + STEP * c + s


def shuffle_seed(c, s, t) -> int:
    return SHUFFLE_BASE + STEP * c + MULT * s + t


def _runs(z) -> list:
    return [[int(x) for x in g] for _k, g in itertools.groupby(z)]


def run_shuffle(secs, rng) -> list:
    """Each section's maximal runs of equal zone in an order drawn uniformly among those where no two runs of one
    zone meet (redraw on the same generator; more than MAX_DRAWS draws stops)."""
    out = []
    for x in secs:
        runs = _runs(x['zones'])
        n = 0
        while True:
            n += 1
            if n > MAX_DRAWS:
                raise SystemExit(f'stopped: a section needs more than {MAX_DRAWS} draws')
            p = rng.permutation(len(runs))
            if all(runs[p[i]][0] != runs[p[i + 1]][0] for i in range(len(runs) - 1)):
                break
        out.append(dict(x, zones=[z for i in p for z in runs[i]]))
    return out


def run_shuffled_auc(secs, fold, seed, what) -> float:
    rng = np.random.default_rng(seed)
    return _auc(run_shuffle(secs, rng), fold, rng, what)


def null_aucs(secs, fold, c, n=NULLS) -> list:
    return [run_shuffled_auc(secs, fold, null_seed(c, s), f'null, kind {c}, set {s}') for s in range(n)]


def own_p(sim, fold, a, seeds) -> float:
    """p of AUC ``a`` against ``sim`` run-shuffled once per seed: (1 + count >= a) / (len(seeds) + 1)."""
    return zn.p_value([run_shuffled_auc(sim, fold, t, f'run shuffle seed {t}') for t in seeds], a)


def power_sets(secs, fold, c, n=SETS, shuffles=SHUFFLES) -> dict:
    model = zf.fit(secs)
    aucs, ps = [], []
    for s in range(n):
        rng = np.random.default_rng(power_seed(c, s))
        sim = zf._simulate(secs, rng, model=model)
        a = _auc(sim, fold, rng, f'power, kind {c}, set {s}')
        aucs.append(a)
        ps.append(own_p(sim, fold, a, [shuffle_seed(c, s, t) for t in range(shuffles)]))
    return {'aucs': aucs, 'p': ps, 'power': sum(p <= LEVEL for p in ps) / n}


def reading(kind, p, power) -> str:
    if p <= LEVEL:
        return f"the flag's AUC in {kind} is above run-shuffled order"
    if power < POWER_BAR:
        return f'cannot tell at this size in {kind}'
    return f"the flag's AUC in {kind} is not above run-shuffled order"


def summary(readings) -> str:
    above = [k for k in KINDS if readings[k].endswith(' is above run-shuffled order')]
    cannot = [k for k in KINDS if readings[k].startswith('cannot tell')]
    out = f'above run-shuffled order in {len(above)} of 6 kinds ({", ".join(above) or "none"})'
    return out + (f'; cannot tell: ({", ".join(cannot)})' if cannot else '')


def runs_beside(secs) -> dict:
    """Mean number of runs per section of 3 or more paragraphs, and the share of such sections with one run."""
    r = [len(_runs(s['zones'])) for s in secs if len(s['zones']) >= 3]
    return {'mean_runs_3plus': float(np.mean(r)) if r else float('nan'),
            'one_run_share_3plus': (sum(x == 1 for x in r) / len(r)) if r else float('nan')}


def notes(kd) -> list:
    if abs(kd['power'] - POWER_BAR) <= 0.06:
        return [f'power {kd["power"]:.3f} is within 0.06 of 0.8: not settled']
    return []


def above_here_not_zp10(kd) -> bool:
    return kd['reading'].endswith(' is above run-shuffled order') \
        and not kd['zp10_reading'].endswith(' is above shuffled order')


# --- commands -------------------------------------------------------------------------------------------------------

def _code() -> dict:
    return {Path(m.__file__).name: sha256(m.__file__)
            for m in (sys.modules[__name__], zx, zn, zg, zf, zk, zo, zr, zs)}


def stored_files(root) -> dict:
    return {'zp10': (Path(root) / 'moves' / 'zp10-r313' / 'results.json', ZP10_SHA256)}


_load = zx._load


def _observed(data, k, draws) -> float:
    return _checked(zf.kind_figures(zn._of(data['sections'], k), draws)['auc']['point'], f'observed, {k}')


def _settings(nulls, sets, shuffles) -> dict:
    return {'null_seed_base': NULL_BASE, 'power_seed_base': POWER_BASE, 'shuffle_seed_base': SHUFFLE_BASE,
            'seed_step': STEP, 'set_multiplier': MULT, 'nulls': nulls, 'sets': sets, 'shuffles': shuffles,
            'max_draws': MAX_DRAWS, 'level': LEVEL, 'power_bar': POWER_BAR, 'kind_index': INDEX}


def power_cmd(out, root=None, data=None, files=None, nulls=NULLS, sets=SETS, shuffles=SHUFFLES,
              draws=zf.DRAWS) -> dict:
    out = Path(out)
    if (out / 'power.json').exists():
        raise SystemExit('refused: power has run; once only')
    t0 = time.time()
    files = files or stored_files(root)
    z10 = _load(files)['zp10']
    data = data or zn._real_data(root, out)
    res = {'row': ROW, 'command': 'power', 'settings': _settings(nulls, sets, shuffles),
           'zp10_sha256': files['zp10'][1], 'kinds': {}}
    for k in KINDS:
        t1 = time.time()
        c = INDEX[k]
        obs = _observed(data, k, draws)
        if not abs(obs - z10[k]['observed_auc']) <= TOL:
            raise SystemExit(f"stopped: the observed AUC of {k} differs from ZP-10's")
        secs, fold = zn._prep(zn._of(data['sections'], k))
        null = null_aucs(secs, fold, c, nulls)
        _progress(f'{k}: observed and {nulls} nulls done ({time.time() - t1:.0f} s)')
        pw = power_sets(secs, fold, c, sets, shuffles)
        res['kinds'][k] = {'kind_index': c, 'observed_auc': obs, 'null': null, 'power_aucs': pw['aucs'],
                           'power_p': pw['p'], 'power': pw['power'], 'seconds': round(time.time() - t1, 1)}
        _progress(f'{k}: power {pw["power"]:.3f} done ({time.time() - t1:.0f} s)')
    res['code_sha256'] = _code()
    res['seconds'] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    zr._write(out, 'power.json', res)
    return res


def read_cmd(out, root=None, data=None, files=None, nulls=NULLS, sets=SETS, shuffles=SHUFFLES,
             draws=zf.DRAWS) -> dict:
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
    files = files or stored_files(root)
    z10 = _load(files)['zp10']
    if pw.get('zp10_sha256') != files['zp10'][1]:
        raise SystemExit("stopped: ZP-10's sha256 differs from the one power.json recorded")
    data = data or zn._real_data(root, out)
    kinds = {}
    for k in KINDS:
        obs = _observed(data, k, draws)
        if not abs(obs - z10[k]['observed_auc']) <= TOL:
            raise SystemExit(f"stopped: the observed AUC of {k} differs from ZP-10's")
        if not abs(obs - pw['kinds'][k]['observed_auc']) <= TOL:
            raise SystemExit(f"stopped: the observed AUC of {k} differs from power.json's")
        null = pw['kinds'][k]['null']
        p, power = zn.p_value(null, obs), pw['kinds'][k]['power']
        secs, _fold = zn._prep(zn._of(data['sections'], k))
        kd = {'kind_index': INDEX[k], 'observed_auc': obs, 'p': p, 'power': power,
              'reading': reading(k, p, power), 'beside': dict(beside(null, p), **runs_beside(secs)),
              'zp10_reading': z10[k]['reading'], 'zp10_p': z10[k]['p']}
        kd['stated'] = notes(kd)
        kd['above_here_not_zp10'] = above_here_not_zp10(kd)
        kinds[k] = kd
    readings = {k: kinds[k]['reading'] for k in KINDS}
    results = {'row': ROW, 'decision': 'D-056', 'command': 'read', 'built_by': BUILT_BY,
               'readings': readings, 'summary': summary(readings), 'kinds': kinds, 'limits': LIMITS,
               'power_sha256': sha256(out / 'power.json'),
               'stored_sha256': {name: d for name, (_p, d) in files.items()},
               'zp03': {'count_sha256': data.get('count_sha256'), 'sequences_sha256': data.get('sequences_sha256'),
                        'labels': data.get('labels')},
               'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
               'settings': dict(_settings(nulls, sets, shuffles), resamples=draws, quantiles=list(zx.QUANTILES),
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
