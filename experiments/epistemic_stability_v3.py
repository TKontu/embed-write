"""Stability of the two detectors on sentence list version 3 (EP-37; D-030 items 4 and 5). LLM-built numbers; reported
only, no floor; no expert judgment; nothing here is decided.

Caller, its own command line (experiment code, no flag; unwired by design, row EP-37)::

    python -m experiments.epistemic_stability_v3 freeze --root ROOT --model-dir M   (writes OUT/freeze.json; refuses if one is there)
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 python -m experiments.epistemic_stability_v3 run --root ROOT --model-dir M

``OUT`` is ``ROOT/epistemic-dims/stability-v3-r313``. Inputs and their checks are those of ep30 (``epistemic_run_v3.state`` and
``faults``: version-3 frame, units and vectors, ep17 pair vectors), frozen again here with this module's own hash. No new pairs
and no new directions: the directions are built from the stored ep17 pair vectors exactly as ep21 built them
(``epistemic_dims.direction_table``: all pairs, five split halves, one per writer, one per writer and generation) for the two
pair sets ep21 reported (``SETS``), then projected on the version-3 sentence vectors through the EP-24 projection step
(``epistemic_run_v3.scores``), and ``epistemic_dims.stability_report`` (Spearman of the scores of the same kept sentences
under two directions from disjoint pairs) is applied unchanged. The ep21 figures (sentence list version 2) are copied into
the freeze for comparison beside the new ones; no figure decides anything.

Memory: unit texts are streamed (``epistemic_dims.load_numbers``); vectors are memory-mapped and projected in blocks of
``epistemic_projection.BLOCK`` rows; per direction one float score per sentence is held.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_pairs as ep
from experiments import epistemic_projection as pj
from experiments import epistemic_run_v3 as rv

HERE = Path(__file__).resolve().parent
RUN = 'stability-v3-r313'
DETECTORS = (ep.GENERAL, ep.FRAME)
SETS = {'ep21': {'length': True}, 'ep21_all_writers': {'length': True, 'writers': 'all'}}
KINDS = ('split_half', 'between_writers', 'between_seeds', 'single_generations', 'single_generations_of_two_writers')


def paths_of(root, model_dir) -> dict:
    return rv.paths_of(root, model_dir) | {'out': Path(root) / 'epistemic-dims' / RUN}


def old_figures(metrics: dict) -> dict:
    """{set: {detector: {kind: {min, median}}}} of the ep21 metrics (sentence list version 2)."""
    return {s: {d: {k: {m: metrics['sets'][s]['dimensions'][d]['stability'][k][m] for m in ('min', 'median')}
                    for k in KINDS} for d in DETECTORS} for s in SETS}


def _state(paths) -> dict:
    metrics = json.loads((Path(paths['ep21']) / 'metrics.json').read_text())
    return rv.state(paths) | {'stability_code': ec.sha256(Path(__file__).resolve()), 'detectors': list(DETECTORS),
                              'sets': SETS, 'ep21_figures': old_figures(metrics)}


def freeze(paths) -> dict:
    target = Path(paths['out']) / 'freeze.json'
    if target.exists():
        raise SystemExit('refused: freeze.json is there already; one freeze')
    s = _state(paths)
    if found := rv.faults(s):
        raise SystemExit(f'refused: {"; ".join(found)}')
    record = s | {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(paths) -> dict:
    target = Path(paths['out']) / 'freeze.json'
    if not target.exists():
        raise SystemExit('refused: no freeze.json; run freeze first')
    record, s = json.loads(target.read_text(encoding='utf-8')), json.loads(json.dumps(_state(paths)))
    wrong = [f'{k} differs from freeze.json' for k, v in s.items() if record.get(k) != v] + rv.faults(s)
    if wrong:
        raise SystemExit(f'refused: {"; ".join(wrong)}')
    return record


def stability(tables: dict, score_of, keep) -> dict:
    """{detector: stability_report} for ``tables`` {detector: {direction name: vector}}; ``score_of(dirs)`` gives
    {name: score per sentence} and ``keep`` selects the kept sentences."""
    out = {}
    for d, table in tables.items():
        got = score_of(table)
        out[d] = dims.stability_report({k: np.asarray(v, float)[keep] for k, v in got.items()})
    return out


def beside(new: dict, old: dict) -> dict:
    """{set: {detector: {kind: {version_2, version_3, change}}}} of the lowest figure."""
    return {s: {d: {k: {'version_2': old[s][d][k]['min'], 'version_3': new[s][d][k]['min'],
                        'change': round(new[s][d][k]['min'] - old[s][d][k]['min'], 4)} for k in KINDS}
                for d in new[s]} for s in new}


def run(paths) -> dict:
    target = Path(paths['out']) / 'run.json'
    if target.exists():
        raise SystemExit('refused: run.json is there already; one run per freeze')
    record = check_freeze(paths)
    began = time.perf_counter()
    nums = dims.load_numbers(paths['units'], (dims.LEXICON,))
    keep = nums['keep']
    vm, dm = record['vector_marks'][dims.UNIT]['model_sha256'], record['pair_vectors_model']
    pv = dims.PairVectors(paths['ep17'])
    figures, directions = {}, {}
    for s, which in SETS.items():
        rows = dims.pair_rows('ep17', **which)
        tables = {d: dims.direction_table(pv.diffs(rows[d]), rows[d]) for d in DETECTORS}
        directions[s] = {d: {'pairs': len(rows[d]), 'directions': len(t), 'writers': sorted({r['writer'] for r in rows[d]})}
                         for d, t in tables.items()}
        figures[s] = dims.clean(stability(tables, lambda t: rv.scores(paths['vectors'], dims.UNIT, t, vm, dm), keep))
        print(s, flush=True)
    out = {'run': RUN, 'freeze_sha256': ec.sha256(Path(paths['out']) / 'freeze.json'), 'frozen_at': record['frozen_at'],
           'sentences': len(keep), 'kept': int(keep.sum()), 'directions': directions, 'stability': figures,
           'beside_ep21': beside(figures, record['ep21_figures']), 'seconds': round(time.perf_counter() - began),
           'peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), 'peak_vectors_held': pj.BLOCK}
    target.write_text(json.dumps(out, indent=1, allow_nan=False), encoding='utf-8')
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('freeze', 'run'))
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    args = ap.parse_args(argv)
    paths = paths_of(args.root, args.model_dir)
    if args.cmd == 'freeze':
        record = freeze(paths)
        print(json.dumps({k: record[k] for k in ('frame_sha256', 'vectors', 'sets', 'frozen_at')}, indent=1))
        print('freeze_sha256', ec.sha256(Path(paths['out']) / 'freeze.json'))
    else:
        out = run(paths)
        print(json.dumps({k: out[k] for k in ('beside_ep21', 'directions', 'seconds', 'peak_rss_mb')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
