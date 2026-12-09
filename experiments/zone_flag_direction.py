"""ZP-12: is the flag's AUC above what the same sections give with each section reversed with probability one half (D-056).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.zone_flag_direction power --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_flag_direction read  --root ROOT --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp12-r313``). Each command refuses a second run;
``read`` refuses without ``power``'s file (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-12 of ``docs/todo-09-corpus.md`` (D-034, D-056). Labels, sequences and kinds are as
ZP-10 (``zone_flag_null._real_data``, ``_of``, ``_prep``, ``KINDS``, ``INDEX``; text order, D-057). ``zone_flag``'s
and ``zone_flag_null``'s functions and ``zone_flag_shuffle``'s ``_checked``, ``_auc`` and ``beside`` are reused
unchanged; ``zone_flag_runs`` is imported only so its code sha256 is recorded, no function of it changed.

Readings of the row's wording by the lane, deciding nothing beyond it: K is the kind's name, c its index; the
section beside figures (sections of 2 or more paragraphs, share that read the same both ways) are taken over the
kind's sections as ``_prep`` keeps them (the sections the null flips); ZP-10's and ZP-11's sha256 are pinned, stored
in ``power.json`` and checked again by ``read``; a missing file stops the run; the module's note states only a
power within 0.06 of 0.8; a kind whose reading differs from ZP-11's is flagged in ``differs_from_zp11``.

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
from experiments import zone_flag_runs as zu
from experiments import zone_flag_shuffle as zx
from experiments import zone_gap as zg
from experiments import zone_order as zo
from experiments import zone_role as zr
from experiments import zone_sequences as zs

ROW = 'ZP-12'
KINDS = zn.KINDS
INDEX = zn.INDEX
NULLS, SETS, SHUFFLES = 2000, 200, 399
NULL_BASE, POWER_BASE, SHUFFLE_BASE, STEP, MULT = 71000003, 72000003, 73000003, 100000, 400
LEVEL = 0.05 / 6
POWER_BAR = 0.8
ZP10_SHA256 = '2fd55e36a0d1a0414d044445782d25423d2fe2ec0846a9051a0f2c62607b505d'
ZP11_SHA256 = '06a45a9157a92d6d80682081c21246e2d4ed002b9f2326e77667fe8156e81182'
TOL = 1e-9
BUILT_BY = 'LLM-built labels agreed by two readers; no expert judgment; machine-computed figures'
LIMITS = [
    'machine-moved paragraphs, not real misplacements',
    "the null keeps every section's runs, their zones and lengths and every pair of neighbouring paragraphs, and "
    'removes only the direction, section by section; so "above" means the flag uses direction in some form, which '
    "includes which zone opens and which closes a section, and is still not a test of ZP-04's six-step order as such",
    '"not above" or "cannot tell" does not say the order has no direction, only that this flag on moved paragraphs '
    'does not show its use at this size',
    'a section that reads the same both ways gives the null no freedom, and a kind with n free sections has at most '
    '2^n null configurations, so a kind with few sections has a coarse null (the distinct-value count is reported '
    'beside)',
    'in a null set the fold models are fitted on flipped sections, so the null is on average what a model of '
    'neighbourhood without direction reaches',
    'a single null set keeps a chance imbalance of direction, and the unflipped and the fully reversed configurations '
    'each occur with probability 2^-n, so with n free sections p cannot be expected much under 2^-n',
    "the null's mean is expected above 0.5; it is reported beside and is no warning",
    'a moved paragraph is drawn after the flip by the same generator, so plants differ between the observed run and '
    'each null set, as in ZP-10 and ZP-11',
    "a kind whose reading here differs from ZP-11's is stated as such, and biology's ZP-11 reading rested on p 0.0080 "
    'against 0.00833 with power 0.250, so biology is read here with that weight whatever it shows',
    'six tests at 0.05/6',
    'p cannot be under 1/2,001',
    "power is overstated (model fitted on the same sections; ZP-09's audit passed such a device at 0.055 to 0.485 "
    'with no order), of a 399-flip test, from 200 sets, so a power within 0.06 of 0.8 is stated as not settled and '
    'no power figure is a detection probability',
    "power is against the model fitted on the kind's own sections, so a kind whose sections carry little direction "
    'has low power by construction and reads "cannot tell", which then says nothing about size',
    'one plant draw per set, as ZP-08',
    "the bars were set with ZP-10's and ZP-11's figures in view",
    'LLM-built labels agreed by two readers, no expert judgment, one corpus']

sha256 = zs.sha256
_json = zr._json
_checked = zx._checked
_auc = zx._auc
beside = zx.beside


def _progress(msg):
    print(f'[zone_flag_direction {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


def null_seed(c, s) -> int:
    return NULL_BASE + STEP * c + s


def power_seed(c, s) -> int:
    return POWER_BASE + STEP * c + s


def shuffle_seed(c, s, t) -> int:
    return SHUFFLE_BASE + STEP * c + MULT * s + t


def flip(secs, rng) -> list:
    """Each section, in the given order: one draw ``b = int(rng.integers(0, 2))``; ``zones`` reversed when b is 1,
    kept when 0 (the draw is made for every section); every other key kept."""
    out = []
    for x in secs:
        b = int(rng.integers(0, 2))
        out.append(dict(x, zones=list(x['zones'])[::-1] if b == 1 else list(x['zones'])))
    return out


def flipped_auc(secs, fold, seed, what) -> float:
    rng = np.random.default_rng(seed)
    return _auc(flip(secs, rng), fold, rng, what)


def null_aucs(secs, fold, c, n=NULLS) -> list:
    return [flipped_auc(secs, fold, null_seed(c, s), f'null, kind {c}, set {s}') for s in range(n)]


def own_p(sim, fold, a, seeds) -> float:
    """p of AUC ``a`` against ``sim`` flipped once per seed: (1 + count >= a) / (len(seeds) + 1)."""
    return zn.p_value([flipped_auc(sim, fold, t, f'flip seed {t}') for t in seeds], a)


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
        return f"the flag's AUC in {kind} is above direction-scrambled order"
    if power < POWER_BAR:
        return f'cannot tell at this size in {kind}'
    return f"the flag's AUC in {kind} is not above direction-scrambled order"


def summary(readings) -> str:
    above = [k for k in KINDS if readings[k].endswith(' is above direction-scrambled order')]
    cannot = [k for k in KINDS if readings[k].startswith('cannot tell')]
    out = f'above direction-scrambled order in {len(above)} of 6 kinds ({", ".join(above) or "none"})'
    return out + (f'; cannot tell: ({", ".join(cannot)})' if cannot else '')


def distinct(null) -> int:
    return len(set(null))


def direction_beside(secs) -> dict:
    """Number of sections of 2 or more paragraphs, and the share of them that read the same both ways."""
    r = [list(s['zones']) for s in secs if len(s['zones']) >= 2]
    return {'sections_2plus': len(r),
            'same_both_ways_share_2plus': (sum(z == z[::-1] for z in r) / len(r)) if r else float('nan')}


def notes(kd) -> list:
    if abs(kd['power'] - POWER_BAR) <= 0.06:
        return [f'power {kd["power"]:.3f} is within 0.06 of 0.8: not settled']
    return []


def _form(r) -> str:
    return 'cannot tell' if r.startswith('cannot tell') else ('not above' if ' is not above ' in r else 'above')


def differs_from_zp11(kd) -> bool:
    return _form(kd['reading']) != _form(kd['zp11_reading'])


# --- commands -------------------------------------------------------------------------------------------------------

def _code() -> dict:
    return {Path(m.__file__).name: sha256(m.__file__)
            for m in (sys.modules[__name__], zu, zx, zn, zg, zf, zk, zo, zr, zs)}


def stored_files(root) -> dict:
    return {'zp10': (Path(root) / 'moves' / 'zp10-r313' / 'results.json', ZP10_SHA256),
            'zp11': (Path(root) / 'moves' / 'zp11-r313' / 'results.json', ZP11_SHA256)}


_load = zx._load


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
    z10 = _load(files)['zp10']
    data = data or zn._real_data(root, out)
    res = {'row': ROW, 'command': 'power', 'settings': _settings(nulls, sets, shuffles),
           'zp10_sha256': files['zp10'][1], 'zp11_sha256': files['zp11'][1], 'kinds': {}}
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
    got = _load(files)
    z10, z11 = got['zp10'], got['zp11']
    if pw.get('zp10_sha256') != files['zp10'][1] or pw.get('zp11_sha256') != files['zp11'][1]:
        raise SystemExit("stopped: ZP-10's or ZP-11's sha256 differs from the one power.json recorded")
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
              'reading': reading(k, p, power), 'beside': dict(beside(null, p), null_distinct=distinct(null), **direction_beside(secs)),
              'zp10_reading': z10[k]['reading'], 'zp10_p': z10[k]['p'],
              'zp11_reading': z11[k]['reading'], 'zp11_p': z11[k]['p']}
        kd['stated'] = notes(kd)
        kd['differs_from_zp11'] = differs_from_zp11(kd)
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
