"""ZP-06: does the out-of-order flag still find a moved paragraph when the zones are one LLM reader's (D-056).

Caller: its own command line; unwired by design::

    OMP_NUM_THREADS=2 python -m experiments.zone_flag_reader power --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_flag_reader read  --root ROOT --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp06-r313``). Each command refuses a second run;
``read`` refuses without ``power``'s file (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-06 of ``docs/todo-09-corpus.md`` (D-034, D-056). ``experiments.zone_flag._real_data``
is called first (ZP-05's rebuild must hold); then ZP-01's inputs are loaded again by the same unchanged functions and
``zone_probe.collect_labels`` gives each reader's answers. Everything else is ``zone_flag``'s, reused unchanged
(``kind_figures``, ``kind_power``, ``reading``), with the points its docstring fixes.

Points the row leaves silent, fixed here before any figure, deciding nothing beyond the row:
- the stop on an answer outside the zone list covers every answer of the reader being built, drawn or not;
- a section's text position is its index in the document, by ``zone_flag.text_positions`` (D-057);
- the agreed share counts a native as agreed when the other reader's answer equals R's zone; natives are the
  paragraphs of R's sections of 3 or more in the cell (sections of 2 or more kept, as ``kind_figures`` keeps them);
- a summary's caveat names the cells that carry it.

Memory: zone indices, scores and document keys only. Zones are LLM-built (one reader each); every figure is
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

ROW = 'ZP-06'
READERS = ('minimax', 'deepseek')  # zone_probe.MODELS order: reader 0, reader 1
NAMES = {'minimax': 'MiniMax-M3', 'deepseek': 'deepseek-v4-flash'}
KINDS = zf.KINDS
ZP05_SHA256 = '720ee4981dd094d98ac1b33b6c04638883de39f1f09537f3893f90ff0a26bc89'
LIMITS = [
    'a first-order model also scores a broken run of one zone, so the main figure is order and persistence together; '
    'the persistence-only figure beside it is to be read with it',
    "one reader's zones have no check here, so a native may carry a wrong zone, and the figure says whether moves "
    "stand out from that reader's own order, not whether its zones are right",
    'the two kinds were chosen for having shown order on these same documents, so the figure is optimistic even held '
    'out by document',
    'machine-moved paragraphs are not real misplacements; a move stays inside its section',
    'only drawn paragraphs the reader zoned, so sequences are broken',
    "a moved paragraph also changes its old neighbours' steps, which the natives do not show",
    'few documents, percentile intervals narrower than nominal',
    'power is fitted on the same sections, so it is overstated (indicative only); it is against 0.5 only',
    "the two readers are the trial readers on the documents their agreement was measured on, and each reader's model "
    'is fitted on its own zones',
    "the two readers' cells share documents and are not independent",
    'the per-cell readings and the summary "holds with one of the two readers" get two chances per kind at 97.5 %, '
    "with no correction for the two readers (the planner's bar)",
    "the bars were set with ZP-05's figures in view (engineering 0.57, social-science 0.68 on agreed labels, the "
    'corrected run)',
    'LLM-built labels, one reader each; no expert judgment; one draw']

sha256 = zs.sha256
_json = zr._json


def _progress(msg):
    print(f'[zone_flag_reader {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


# --- cells ----------------------------------------------------------------------------------------------------------

def cell_index(reader, kind) -> int:
    return 10 * READERS.index(reader) + KINDS.index(kind)


def cell_name(reader, kind) -> str:
    return f"{kind} with {NAMES[reader]}'s zones"


def reader_sections(drawn, secs, got, reader, area_of, halves) -> dict:
    """R's sections in ``zone_flag`` form, each with per-paragraph 'agreed' flags (the other reader gave R's zone)."""
    mine, other = got[reader], got[READERS[1 - READERS.index(reader)]]
    bad = sum(z is not None and z not in zs.ZONES for z in mine.values())
    if bad:
        raise SystemExit(f'stopped: {bad} answers of {reader} outside the zone list')
    from experiments import zone_probe as zp
    labels = [(x, mine[x]) for x in zp.draw_order(drawn) if mine.get(x) is not None]
    sections, _dropped = zr.build_sections(drawn, secs, labels, area_of, halves)
    pos = zf.text_positions(secs, [(s['doc_key'], s['section']) for s in sections])
    out = []
    for s in sections:
        key = (s['doc_key'], s['section'])
        out.append({'doc': s['doc_key'], 'kind': s['area'], 'start': pos[key],
                    'zones': [zs.ZONES.index(z) for z in s['agreed']['zones']],
                    'agreed': [other.get((key, p)) == mine[(key, p)] for p in s['pars']]})
    return {'sections': out, 'labels': len(labels)}


def agreed_native_share(secs):
    nat = [a for s in secs if len(s['zones']) >= 3 for a in s['agreed']]
    return (sum(nat) / len(nat)) if nat else None


def _bare(secs) -> list:
    return [{k: v for k, v in s.items() if k not in ('agreed', 'reader')} for s in secs]


def cell_figures(secs, draws=zf.DRAWS) -> dict:
    fig = zf.kind_figures(_bare(secs), draws)
    fig['agreed_native_share'] = agreed_native_share([s for s in secs if len(s['zones']) >= 2])
    return fig


def cell_power(secs, reader, kind, sets=zf.SETS, draws=zf.SET_DRAWS) -> dict:
    return zf.kind_power(_bare(secs), cell_index(reader, kind), sets, draws)


def _finds(r) -> bool:
    return r.startswith('the flag finds moved paragraphs')


def summary(kind, readings) -> str:
    """readings: {reader: the cell's reading sentence}."""
    hold = [r for r in READERS if _finds(readings[r])]
    if len(hold) == 2:
        out = f"holds with one reader's zones in {kind}"
    elif len(hold) == 1:
        out = f'holds with one of the two readers in {kind} ({NAMES[hold[0]]})'
    elif any(readings[r].startswith('cannot tell') for r in READERS):
        out = f"cannot tell with one reader's zones in {kind}"
    else:
        out = f"does not hold with one reader's zones in {kind}"
    cav = [NAMES[r] for r in READERS if zf.FP_CAVEAT in readings[r]]
    return out + (f' {zf.FP_CAVEAT} (in the cell of {", ".join(cav)})' if cav else '')


# --- real data ------------------------------------------------------------------------------------------------------

def _real_data(root, out):
    from experiments import moves_zones as mz
    from experiments import zone_context as zc
    from experiments import zone_probe as zp
    base = zf._real_data(root, out)  # stops unless ZP-05's rebuild holds
    if tuple(zp.MODELS) != READERS:
        raise SystemExit('stopped: zone_probe.MODELS order differs from the row')
    record, _ = zc.load_record()
    paths = zc.check_inputs(record, Path(root))
    zout = paths['zp01 freeze.json'].parent
    f, _rec, zpaths, zsrc, secs, drawn, wins = zp._setup(Path(root), zout)
    if tuple(zsrc['zones']) + (zp.OTHER,) != zs.ZONES:
        raise SystemExit('stopped: the zone list differs from zone_sequences.ZONES')
    got = zp.collect_labels(zout, wins)
    area_of = mz.areas_of(zpaths['frame.jsonl'])
    sections, labels = [], {}
    for r in READERS:
        rs = reader_sections(drawn, secs, got, r, area_of, f['halves'])
        labels[r] = rs['labels']
        sections += [dict(s, reader=r) for s in rs['sections'] if s['kind'] in KINDS]
    return {'sections': sections, 'labels': labels, 'zp05_rebuild': {'labels': base['labels'],
            'sections': len(base['sections'])}, 'inputs_sha256': base['inputs_sha256']}


def _of(secs, reader, kind):
    return [s for s in secs if s['reader'] == reader and s['kind'] == kind]


def _cells():
    return [(r, k) for r in READERS for k in KINDS]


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
                        'level': zf.LEVEL, 'bar': zf.POWER_BAR, 'smoothing': zs.ALPHA}}
    for r, k in _cells():
        c, t1 = cell_index(r, k), time.time()
        p = cell_power(_of(data['sections'], r, k), r, k, sets, draws)
        res['power'][str(c)] = dict(p, reader=r, kind=k, seconds=round(time.time() - t1, 1))
        _progress(f'power cell {c} done')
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
    cells = {}
    for r, k in _cells():
        c = str(cell_index(r, k))
        fig = cell_figures(_of(data['sections'], r, k), draws)
        p, fp = pw['power'][c]['power'], pw['power'][c]['independent_rate']
        ref = {key: z5[k]['auc'][key] for key in ('point', zf.KEY, zf.KEY95)}
        cells[c] = dict(fig, reader=r, kind=k, name=cell_name(r, k), power=p, independent_rate=fp,
                        reading=zf.reading(cell_name(r, k), fig, p, fp), zp05_auc=ref,
                        auc_minus_zp05=fig['auc']['point'] - ref['point'])
    readings = {c: v['reading'] for c, v in cells.items()}
    summaries = {k: summary(k, {r: readings[str(cell_index(r, k))] for r in READERS}) for k in KINDS}
    results = {'row': ROW, 'decision': 'D-056', 'command': 'read',
               'built_by': 'LLM-built labels, one reader each; machine-computed figures; no expert judgment',
               'readings': readings, 'summaries': summaries, 'cells': cells, 'limits': LIMITS,
               'power_sha256': sha256(out / 'power.json'), 'zp05_results_sha256': zdigest,
               'labels': data.get('labels'), 'zp05_rebuild': data.get('zp05_rebuild'),
               'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
               'settings': {'resamples': draws, 'folds': zf.FOLDS, 'fold_seed': zf.FOLD_SEED,
                            'plant_seed': zf.PLANT_SEED, 'boot_seed': zf.BOOT_SEED, 'perm_seed': zf.PERM_SEED,
                            'level': zf.LEVEL, 'beside_level': zf.BESIDE_LEVEL, 'bar': zf.BAR,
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
