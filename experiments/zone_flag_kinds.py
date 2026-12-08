"""ZP-07: does the out-of-order flag find a moved paragraph in the four kinds where no zone order was shown (D-056).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.zone_flag_kinds power --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_flag_kinds read  --root ROOT --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp07-r313``). Each command refuses a second run;
``read`` refuses without ``power``'s file (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-07 of ``docs/todo-09-corpus.md`` (D-034, D-056). Labels and sequences are ZP-05's, by
``experiments.zone_flag._real_data`` unchanged (text order by section index, D-057); everything else is
``zone_flag``'s, reused unchanged (``kind_figures``, ``kind_power`` and what they call).

Points the row leaves silent, fixed here before any figure, deciding nothing beyond the row:
- "fewer than 5 documents" counts the kind's documents with a section of 2 or more agreed paragraphs (those folded);
- the summary's caveat is one "(caveat: K)" per kind carrying it, in kind-index order;
- ZP-03's power of part O is quoted as its record gives it (two decimals).

Memory: zone indices, scores and document keys only. Zones are LLM-built (two readers agreed); every figure is
machine-computed; no expert judgment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from experiments import zone_flag as zf
from experiments import zone_order as zo
from experiments import zone_role as zr
from experiments import zone_sequences as zs

ROW = 'ZP-07'
KINDS = ('biology', 'computing', 'physics', 'top10')
INDEX = {'biology': 2, 'computing': 3, 'physics': 4, 'top10': 5}
EXPECT = {'biology': 53, 'computing': 239, 'physics': 112, 'top10': 189}
ZP03_POWER = {'biology': 0.21, 'computing': 0.75, 'physics': 0.15, 'top10': 0.18}  # docs/discovery/zone-role-r313.md
LEVEL = 100.0 * (1 - 0.05 / 4)
LEVELS = (LEVEL, zf.LEVEL, zf.BESIDE_LEVEL)
KEY = zs.ci_key(LEVEL)
MIN_DOCS = zf.FOLDS
ZP05_SHA256 = '720ee4981dd094d98ac1b33b6c04638883de39f1f09537f3893f90ff0a26bc89'
BUILT_BY = 'LLM-built labels agreed by two readers; no expert judgment; machine-computed figures'
LIMITS = [
    'a first-order model also scores a broken run of one zone, so the main figure is order and persistence together; '
    'the persistence-only figure beside it is to be read with it',
    'a ceiling: the zones are the agreed labels of two LLM readers, which no single reader of new text will match',
    'these four kinds showed no order in ZP-03, at low power, so a reading here is not evidence of order or its absence',
    'machine-moved paragraphs are not real misplacements; a move stays inside its section',
    'only agreed paragraphs, so sequences are broken',
    "a moved paragraph also changes its old neighbours' steps, which the natives do not show",
    'few documents per kind (6 to 12), so percentile intervals are narrower than nominal and a kind may read '
    '"cannot tell"',
    'power decided at 97.5 %, not 98.75 %, and fitted on the same sections, so it is overstated (indicative only); '
    'it is against 0.5 only',
    "the bars were set with ZP-05's and ZP-06's figures in view",
    'LLM-built labels agreed by two readers; no expert judgment; one draw']

sha256 = zs.sha256
_json = zr._json


def _progress(msg):
    print(f'[zone_flag_kinds {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


def kind_index(kind) -> int:
    return INDEX[kind]


def _enough(secs):
    n = len({s['doc'] for s in secs if len(s['zones']) >= 2})
    if n < MIN_DOCS:
        raise SystemExit(f'stopped: a kind has {n} documents, fewer than {MIN_DOCS}')


def check_counts(secs):
    got = {k: sum(len(s['zones']) for s in secs if s['kind'] == k and len(s['zones']) >= 2) for k in KINDS}
    if got != EXPECT:
        raise SystemExit(f"stopped: rebuilt paragraphs {got}; not ZP-03's {EXPECT}")


def figures(secs, draws=zf.DRAWS) -> dict:
    _enough(secs)
    return zf.kind_figures(secs, draws, levels=LEVELS)


def power_of(secs, kind, sets=zf.SETS, draws=zf.SET_DRAWS) -> dict:
    _enough(secs)
    return zf.kind_power(secs, kind_index(kind), sets, draws)


def reading(kind, fig, pw, fp) -> str:
    """``zone_flag.reading``'s rule and sentence, at the 98.75 % interval."""
    lo, hi = fig['auc'][KEY]
    if lo > zf.BAR:
        r = f'the flag finds moved paragraphs in {kind}'
    elif lo > 0.5:
        r = f'the flag finds moved paragraphs weakly in {kind}' + ('; the interval includes 0.60' if hi >= zf.BAR else '')
    elif pw < zf.POWER_BAR:
        r = f'cannot tell at this size in {kind}'
    else:
        r = f'the flag does not find moved paragraphs in {kind}'
    return r + (' ' + zf.FP_CAVEAT if fp > zf.FP_BAR else '')


def summary(readings) -> str:
    """readings: {kind: its reading sentence}."""
    finds = [k for k in KINDS if readings[k].startswith('the flag finds moved paragraphs')]
    if len(finds) >= 3:
        out = 'the flag carries to kinds with no shown order'
    elif finds:
        out = f'the flag carries to some kinds with no shown order ({", ".join(finds)})'
    elif any(readings[k].startswith('cannot tell') for k in KINDS):
        out = 'cannot tell whether the flag carries'
    else:
        out = 'the flag does not carry to kinds with no shown order'
    return out + ''.join(f' (caveat: {k})' for k in KINDS if zf.FP_CAVEAT in readings[k])


# --- real data ------------------------------------------------------------------------------------------------------

def _real_data(root, out):
    base = zf._real_data(root, out)  # its hash checks and stops
    check_counts(base['sections'])
    return dict(base, sections=[s for s in base['sections'] if s['kind'] in KINDS])


def _of(secs, kind):
    return [s for s in secs if s['kind'] == kind]


def _code() -> dict:
    return {Path(m.__file__).name: sha256(m.__file__) for m in (sys.modules[__name__], zf, zo, zr, zs)}


def zp05_file(root) -> Path:
    return Path(root) / 'moves' / 'zp05-r313' / 'corrected' / 'results.json'


# --- commands -------------------------------------------------------------------------------------------------------

def power_cmd(out, root=None, data=None, sets=zf.SETS, draws=zf.SET_DRAWS) -> dict:
    out = Path(out)
    if (out / 'power.json').exists():
        raise SystemExit('refused: power has run; once only')
    t0 = time.time()
    data = data or _real_data(root, out)
    res = {'row': ROW, 'command': 'power', 'power': {},
           'settings': {'sets': sets, 'resamples': draws, 'seed': zf.POWER_SEED, 'independent_seed': zf.NULL_SEED,
                        'level': zf.LEVEL, 'bar': zf.POWER_BAR, 'smoothing': zs.ALPHA, 'kind_index': INDEX}}
    for k in KINDS:
        t1 = time.time()
        res['power'][k] = dict(power_of(_of(data['sections'], k), k, sets, draws), seconds=round(time.time() - t1, 1))
        _progress(f'power {k} done')
    res['code_sha256'] = _code()
    res['seconds'] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    zr._write(out, 'power.json', res)
    return res


def read_cmd(out, root=None, data=None, zp05=None, draws=zf.DRAWS) -> dict:
    out = Path(out)
    if not (out / 'power.json').exists():
        raise SystemExit('refused: power has not written power.json')
    if (out / 'results.json').exists():
        raise SystemExit('refused: read has run; once only')
    t0 = time.time()
    zpath, zdigest = zp05 or (zp05_file(root), ZP05_SHA256)
    if sha256(zpath) != zdigest:
        raise SystemExit("stopped: ZP-05's corrected results.json sha256 differs from the pin")
    z5 = json.loads(Path(zpath).read_text(encoding='utf-8'))['kinds']
    pw = json.loads((out / 'power.json').read_text(encoding='utf-8'))
    data = data or _real_data(root, out)
    kinds = {}
    for k in KINDS:
        fig = figures(_of(data['sections'], k), draws)
        p, fp = pw['power'][k]['power'], pw['power'][k]['independent_rate']
        kinds[k] = dict(fig, kind_index=INDEX[k], power=p, independent_rate=fp, reading=reading(k, fig, p, fp),
                        zp03_power=ZP03_POWER[k])
    readings = {k: kinds[k]['reading'] for k in KINDS}
    results = {'row': ROW, 'decision': 'D-056', 'command': 'read', 'built_by': BUILT_BY,
               'readings': readings, 'summary': summary(readings), 'kinds': kinds, 'limits': LIMITS,
               'zp05_auc': {k: {key: z5[k]['auc'][key] for key in ('point', zf.KEY, zf.KEY95)} for k in zf.KINDS},
               'zp05_results_sha256': zdigest, 'power_sha256': sha256(out / 'power.json'),
               'zp03': {'count_sha256': data.get('count_sha256'), 'sequences_sha256': data.get('sequences_sha256'),
                        'labels': data.get('labels')},
               'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
               'settings': {'resamples': draws, 'folds': zf.FOLDS, 'fold_seed': zf.FOLD_SEED,
                            'plant_seed': zf.PLANT_SEED, 'boot_seed': zf.BOOT_SEED, 'perm_seed': zf.PERM_SEED,
                            'level': LEVEL, 'beside_levels': [zf.LEVEL, zf.BESIDE_LEVEL], 'bar': zf.BAR,
                            'smoothing': zs.ALPHA, 'quantiles': list(zf.QUANTILES)},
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
        res = {'results_sha256': sha256(Path(a.out) / 'results.json')}
    print(json.dumps(_json(res), indent=1))


if __name__ == '__main__':
    main()
