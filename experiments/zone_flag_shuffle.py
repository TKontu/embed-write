"""ZP-10: is the flag's AUC above what the same sections give with their zones shuffled within each section (D-056).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.zone_flag_shuffle power --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_flag_shuffle read  --root ROOT --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp10-r313``). Each command refuses a second run;
``read`` refuses without ``power``'s file (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-10 of ``docs/todo-09-corpus.md`` (D-034, D-056). Labels, sequences and kinds are as
ZP-08 (``zone_flag_null._real_data``, ``_of``, ``_prep``, ``KINDS``, ``INDEX``; text order, D-057). ``zone_flag``'s,
``zone_flag_null``'s and ``zone_gap``'s functions are reused unchanged.

Readings of the row's wording by the planner, deciding nothing beyond it: K is the kind's name, c its index; a
section's fold is ``fold[s['doc']]``; ``power`` checks each recomputed observed AUC against ZP-08's before storing;
``read`` checks it against ZP-08's file and ``power.json``; ZP-09's sha256 is pinned, stored in ``power.json`` and
checked again by ``read``; a missing ZP-08 or ZP-09 file stops the run.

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
from experiments import zone_gap as zg
from experiments import zone_order as zo
from experiments import zone_role as zr
from experiments import zone_sequences as zs

ROW = 'ZP-10'
KINDS = zn.KINDS
INDEX = zn.INDEX
NULLS, SETS, SHUFFLES = 2000, 200, 399
NULL_BASE, POWER_BASE, SHUFFLE_BASE, STEP, MULT = 51000003, 52000003, 53000003, 100000, 400
LEVEL = 0.05 / 6
POWER_BAR = 0.8
QUANTILES = (0.95, 0.99, 1 - 0.05 / 6)
ZP08_SHA256 = 'b2c7902298da56b3b243c40ae63651202a7a3b2628570c2a5feaee698da22a39'
ZP09_SHA256 = '68008dd3aaf3bc3041ab049164def64610212f2fca349d4db9b59482f72584a6'
TOL = 1e-9
BUILT_BY = 'LLM-built labels agreed by two readers; no expert judgment; machine-computed figures'
LIMITS = [
    'machine-moved paragraphs, not real misplacements',
    "the null keeps every section's own zones and size and removes only their order within it, so \"above\" means "
    'the flag uses order within sections in some form, not the order ZP-04 described',
    'in a null set the fold models are fitted on shuffled sections',
    "the null's mean is reported beside; a mean over 0.52 or under 0.48 is stated with the reading",
    'six tests at 0.05/6',
    'p cannot be under 1/2,001',
    "power is overstated (model fitted on the same sections; ZP-09's audit passed such a device at 0.055 to 0.485 "
    'with no order), of a 399-shuffle test, from 200 sets, so a power within 0.06 of 0.8 is stated as not settled '
    'and no power figure is a detection probability',
    'one plant draw per set, as ZP-08',
    "the bars were set with ZP-08's audit's beside figures in view",
    'LLM-built labels agreed by two readers, no expert judgment, one corpus']

sha256 = zs.sha256
_json = zr._json


def _progress(msg):
    print(f'[zone_flag_shuffle {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


def null_seed(c, s) -> int:
    return NULL_BASE + STEP * c + s


def power_seed(c, s) -> int:
    return POWER_BASE + STEP * c + s


def shuffle_seed(c, s, t) -> int:
    return SHUFFLE_BASE + STEP * c + MULT * s + t


def _checked(a, what) -> float:
    if not np.isfinite(a):
        raise SystemExit(f'stopped: an AUC is not a number ({what})')
    return float(a)


def _auc(secs, fold, rng, what) -> float:
    it = zf.items(secs, fold, rng)
    return _checked(zf.auc(it['native_score'], it['plant_score']), what)


def shuffled_auc(secs, fold, seed, what) -> float:
    """Shuffle each section's zones, then the flag's items on the same generator continuing."""
    rng = np.random.default_rng(seed)
    return _auc(zg.shuffle(secs, rng), fold, rng, what)


def null_aucs(secs, fold, c, n=NULLS) -> list:
    return [shuffled_auc(secs, fold, null_seed(c, s), f'null, kind {c}, set {s}') for s in range(n)]


def own_p(sim, fold, a, seeds) -> float:
    """p of AUC ``a`` against ``sim`` shuffled once per seed: (1 + count >= a) / (len(seeds) + 1)."""
    return zn.p_value([shuffled_auc(sim, fold, t, f'shuffle seed {t}') for t in seeds], a)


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
        return f"the flag's AUC in {kind} is above shuffled order"
    if power < POWER_BAR:
        return f'cannot tell at this size in {kind}'
    return f"the flag's AUC in {kind} is not above shuffled order"


def summary(readings) -> str:
    above = [k for k in KINDS if readings[k].endswith(' is above shuffled order')]
    cannot = [k for k in KINDS if readings[k].startswith('cannot tell')]
    out = f'above shuffled order in {len(above)} of 6 kinds ({", ".join(above) or "none"})'
    return out + (f'; cannot tell: ({", ".join(cannot)})' if cannot else '')


def beside(null, p) -> dict:
    return {'null_mean': float(np.mean(null)), 'null_sd': float(np.std(null)),
            'null_quantiles': {f'q{x:g}': float(np.quantile(null, x)) for x in QUANTILES},
            'p_at_0.05': p <= 0.05}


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
    return {Path(m.__file__).name: sha256(m.__file__) for m in (sys.modules[__name__], zn, zg, zf, zk, zo, zr, zs)}


def stored_files(root) -> dict:
    m = Path(root) / 'moves'
    return {'zp08': (m / 'zp08-r313' / 'results.json', ZP08_SHA256),
            'zp09': (m / 'zp09-r313' / 'results.json', ZP09_SHA256)}


def _load(files) -> dict:
    out = {}
    for name, (path, digest) in files.items():
        if not Path(path).is_file():
            raise SystemExit(f"stopped: {name}'s results.json is missing")
        if sha256(path) != digest:
            raise SystemExit(f"stopped: {name}'s results.json sha256 differs from the pin")
        out[name] = json.loads(Path(path).read_text(encoding='utf-8'))['kinds']
    return out


def _observed(data, k, draws) -> float:
    return _checked(zf.kind_figures(zn._of(data['sections'], k), draws)['auc']['point'], f'observed, {k}')


def _settings(nulls, sets, shuffles) -> dict:
    return {'null_seed_base': NULL_BASE, 'power_seed_base': POWER_BASE, 'shuffle_seed_base': SHUFFLE_BASE,
            'seed_step': STEP, 'set_multiplier': MULT, 'nulls': nulls, 'sets': sets, 'shuffles': shuffles,
            'level': LEVEL, 'power_bar': POWER_BAR, 'kind_index': INDEX}


def power_cmd(out, root=None, data=None, files=None, nulls=NULLS, sets=SETS, shuffles=SHUFFLES,
              draws=zf.DRAWS) -> dict:
    out = Path(out)
    if (out / 'power.json').exists():
        raise SystemExit('refused: power has run; once only')
    t0 = time.time()
    files = files or stored_files(root)
    z8 = _load(files)['zp08']
    data = data or zn._real_data(root, out)
    res = {'row': ROW, 'command': 'power', 'settings': _settings(nulls, sets, shuffles),
           'zp08_sha256': files['zp08'][1], 'zp09_sha256': files['zp09'][1], 'kinds': {}}
    for k in KINDS:
        t1 = time.time()
        c = INDEX[k]
        obs = _observed(data, k, draws)
        if not abs(obs - z8[k]['observed_auc']) <= TOL:
            raise SystemExit(f"stopped: the observed AUC of {k} differs from ZP-08's")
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
    got = _load(files)
    if pw.get('zp09_sha256') != files['zp09'][1] or pw.get('zp08_sha256') != files['zp08'][1]:
        raise SystemExit("stopped: a stored file's sha256 differs from the one power.json recorded")
    z8, z9 = got['zp08'], got['zp09']
    data = data or zn._real_data(root, out)
    kinds = {}
    for k in KINDS:
        obs = _observed(data, k, draws)
        if not abs(obs - z8[k]['observed_auc']) <= TOL:
            raise SystemExit(f"stopped: the observed AUC of {k} differs from ZP-08's")
        if not abs(obs - pw['kinds'][k]['observed_auc']) <= TOL:
            raise SystemExit(f"stopped: the observed AUC of {k} differs from power.json's")
        null = pw['kinds'][k]['null']
        p, power = zn.p_value(null, obs), pw['kinds'][k]['power']
        kd = {'kind_index': INDEX[k], 'observed_auc': obs, 'p': p, 'power': power,
              'reading': reading(k, p, power), 'beside': beside(null, p),
              'zp08_reading': z8[k]['reading'], 'zp08_p': z8[k]['p'],
              'zp09_reading': z9[k]['reading'], 'zp09_p': z9[k]['p']}
        kd['stated'] = notes(kd)
        kinds[k] = kd
    readings = {k: kinds[k]['reading'] for k in KINDS}
    results = {'row': ROW, 'decision': 'D-056', 'command': 'read', 'built_by': BUILT_BY,
               'readings': readings, 'summary': summary(readings), 'kinds': kinds, 'limits': LIMITS,
               'power_sha256': sha256(out / 'power.json'),
               'stored_sha256': {name: d for name, (_p, d) in files.items()},
               'zp03': {'count_sha256': data.get('count_sha256'), 'sequences_sha256': data.get('sequences_sha256'),
                        'labels': data.get('labels')},
               'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
               'settings': dict(_settings(nulls, sets, shuffles), resamples=draws, quantiles=list(QUANTILES),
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
