"""One distinctness rule on the stored vectors, frozen before the run, with its variant table (EP-27; audit 6 work list 3;
D-023, D-026, D-027). LLM-built numbers.

Caller, its own command line (experiment code, no flag; nothing here is used by product code)::

    python -m experiments.epistemic_distinct freeze PATHS   (writes OUT/freeze.json; refuses if one is there)
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 python -m experiments.epistemic_distinct run PATHS

    PATHS: --out OUT --units UNITS --vectors VECTORS --ep17 EP17

``UNITS`` and ``VECTORS`` are the version-2 sentences and their stored vectors, ``EP17`` the folder of run ep17 (its pair vectors
and freeze). All but ``--out`` are read only. ``freeze`` refuses when the vectors or pair vectors differ from the ep17 freeze;
``run`` refuses without ``OUT/freeze.json`` and when the rule (``RULE``), the code (``code_files``) or the inputs differ from it.
No new pairs and nothing embedded: the directions are those of the stored ep17 pair vectors.

The rule is ``RULE``; ``rule_table`` computes it and ``variant_inputs`` gives the inputs of each published variant. Memory:
unit texts are streamed twice (``epistemic_dims.load_numbers`` and the negation pass); vectors are memory-mapped and projected
in blocks of 8192 rows (``epistemic_dims.project``), the most vectors held at once; per sentence only numbers are held.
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
from experiments import epistemic_directions as ed
from experiments import epistemic_dims as dims
from experiments import epistemic_ep21_variants as ev
from experiments import epistemic_pairs as ep
from experiments import epistemic_stats as es

HERE = Path(__file__).resolve().parent
PATHS = ('out', 'units', 'vectors', 'ep17')

RULE = {
    'name': 'one_distinct',
    'text': (
        'For each judged dimension D, on the sentence scores of the direction of D (stored ep17 pair vectors, headline writers, '
        'pairs of 15 to 30 words in both poles, as set ep21), lexicon 6 markers. One reference for all groups compared: kept '
        'sentences free of the markers and wide families of all four judged dimensions (general\'s wide family, the past '
        'auxiliaries, is a named rival instead) and without negation. Groups: the high and the low marked group of every judged dimension, and two named rival groups, past auxiliary '
        '(the wide family of general) and negation. A rival group of D (another dimension\'s group or a named group) leaves out '
        'every sentence marked on D. Distance of a group: AUC of the group against the reference, pairs only inside one document '
        'and one length class (word counts within a factor of 1.1), minus 0.5. Own: the larger of D\'s own groups\' distances on '
        'D\'s direction, signed so that the right side is positive. Column margin: own minus the largest absolute distance of a '
        'rival group of D on D\'s direction. Row margin: own minus the largest absolute distance of D\'s own groups (without '
        'sentences marked on the other dimension) on the direction of another judged dimension. A group counts only with at least '
        '"least" sentences after the exclusion. Intervals: 2.5 and 97.5 percentiles of the margin over document resamples. Answer: '
        'distinct when both lower bounds are above 0; not distinct when either upper bound is below 0; undecided otherwise; too '
        'few when D has no own group or no rival of the least size.'),
    'judged': list(dims.JUDGED), 'named_rivals': ['past auxiliary', 'negation'], 'strata': 'document x length class',
    'length_step': dims.LENGTH_STEP, 'least': dims.LEAST_GROUP, 'lexicon': dims.LEXICON, 'set': 'ep21',
    'draws': dims.DRAWS, 'seed': dims.BOOT_SEED,
    'negation': ev.NEGATION.pattern,
    'variants': {
        'frozen': 'the rule',
        'document_only': 'no length class: pairs inside one document',
        'length_removed': 'scores after least squares on the log word count and one constant per document; pairs inside one document',
        'least_200': 'least group 200',
        'least_500': 'least group 500',
        'as_strata': 'past auxiliary and negation as strata (document x length class x past x negation) instead of rival groups; '
                     'the reference keeps them',
        'all_writers': 'directions from every writer\'s pairs (15 to 30 words), the rest as the rule',
    },
    'not_a_threshold': 'no G-01 threshold; the answers are reported, not used',
}
SYNTHETIC_VARIANTS = tuple(v for v in RULE['variants'] if v != 'all_writers')  # all_writers changes the directions, not the rule's inputs
ANSWERS = ('distinct', 'not distinct', 'undecided', 'too few')


# --- the rule ---------------------------------------------------------------------------------------

def _distance(score, group, reference, doc, stratum, draws):
    value, boot = es.within_auc(score, group, reference, doc, draws, stratum)
    return value - .5, boot - .5


def _margin(own, own_boot, others) -> dict:
    name, value, boot = max(others, key=lambda x: abs(x[1]))
    most = np.max([np.abs(b) for _, _, b in others], axis=0)
    return {'own': float(own), 'largest_other': float(value), 'other': name, 'value': float(own - abs(value)),
            'ci': es.interval(own_boot - most)}


def rule_table(scores, marks, features, reference, doc, stratum, draws, least) -> dict[str, dict]:
    """{judged dimension: column and row margin, and the answer}, as in ``RULE``.

    ``scores``: {dimension: score per sentence on its direction}, the judged ones; ``marks``: {dimension: {'high', 'low',
    'marked', optional 'free' (default: not marked), the reference side}: bool per sentence}; ``features``: {named rival: bool per sentence} (empty when they are strata);
    ``reference``: bool per sentence; ``stratum``: a number per sentence or None; ``draws``: document resamples."""
    out = {}
    for d in scores:
        own_groups = []
        for pole, sign in (('high', 1), ('low', -1)):
            if marks[d][pole].sum() >= least:
                v, b = _distance(scores[d], marks[d][pole], reference, doc, stratum, draws)
                own_groups.append((pole, sign * v, sign * b))
        column = []
        rivals = [(f'{o} {p}', marks[o][p]) for o in scores if o != d for p in ('high', 'low')] + list(features.items())
        for name, group in rivals:
            group = group & ~marks[d]['marked']
            if group.sum() >= least:
                column.append((name, *_distance(scores[d], group, reference, doc, stratum, draws)))
        row = []
        for o in scores:
            if o == d:
                continue
            for pole, _, _ in own_groups:
                group = marks[d][pole] & ~marks[o]['marked']
                if group.sum() >= least:
                    row.append((f'{pole} on {o}', *_distance(scores[o], group, reference, doc, stratum, draws)))
        entry = {'least': least, 'reference': int(reference.sum()),
                 'groups': {n: int((g & ~marks[d]['marked']).sum()) for n, g in rivals}}
        if not own_groups or not column or not row:
            out[d] = entry | {'answer': 'too few', 'column': None, 'row': None}
            continue
        own = max(g[1] for g in own_groups)
        own_boot = np.max([g[2] for g in own_groups], axis=0)
        col, rw = _margin(own, own_boot, column), _margin(own, own_boot, row)
        lows, highs = (col['ci'][0], rw['ci'][0]), (col['ci'][1], rw['ci'][1])
        answer = 'distinct' if min(lows) > 0 else 'not distinct' if min(highs) < 0 else 'undecided'
        out[d] = entry | {'answer': answer, 'column': col, 'row': rw}
    return out


def variant_inputs(variant: str, data: dict) -> dict:
    """Inputs of ``rule_table`` for one variant. ``data``: scores, marks, features (named rivals), doc, words."""
    if variant not in RULE['variants']:
        raise ValueError(f'unknown variant {variant}')
    scores, marks, features, doc, words = (data[k] for k in ('scores', 'marks', 'features', 'doc', 'words'))
    marker_free = np.logical_and.reduce([m.get('free', ~m['marked']) for m in marks.values()])
    plain = marker_free & np.logical_and.reduce([~f for f in features.values()])
    length = dims.length_class(words)
    inp = {'scores': scores, 'marks': marks, 'features': features, 'reference': plain, 'doc': doc,
           'stratum': length, 'least': RULE['least']}
    if variant == 'document_only':
        inp['stratum'] = None
    elif variant == 'length_removed':
        inp['stratum'] = None
        inp['scores'] = {d: es.residual(s, np.log(np.maximum(words, 1))[:, None], doc) for d, s in scores.items()}
    elif variant in ('least_200', 'least_500'):
        inp['least'] = int(variant[-3:])
    elif variant == 'as_strata':
        code = sum(f.astype(np.int64) << i for i, f in enumerate(features.values()))
        inp |= {'features': {}, 'reference': marker_free, 'stratum': length.astype(np.int64) * 8 + code}
    return inp


# --- freeze -----------------------------------------------------------------------------------------

def code_files() -> dict[str, str]:
    """This module, the run's own frozen files and the variant module it imports."""
    files = {str(Path(__file__).resolve().relative_to(HERE.parent)): ec.sha256(Path(__file__).resolve()),
             'experiments/epistemic_ep21_variants.py': ec.sha256(HERE / 'epistemic_ep21_variants.py')}
    return dims.frozen_files() | files


def _rows_key(**which) -> str:
    return dims._key(dims._lines(dims.pair_rows('ep17', **which)))


def _state(paths) -> dict:
    units, vectors, ep17 = (Path(paths[k]) for k in ('units', 'vectors', 'ep17'))
    return {'rule': RULE, 'code': code_files(),
            'units': {n: ec.sha256(units / n) for n in ('units.json', 'units-sentence.jsonl')},
            'vectors': {n: ec.sha256(vectors / n) for n in ('vectors-sentence.npy', 'vectors-sentence.json')},
            'pair_vectors': {n: ec.sha256(ep17 / n) for n in ('pair-vectors.npy', 'pair-vectors.json')},
            'pairs': {'ep21': _rows_key(length=True), 'all_writers': _rows_key(length=True, writers='all')},
            'ep17_freeze': ec.sha256(ep17 / 'freeze.json')}


def _faults(state, paths) -> list[str]:
    old = json.loads((Path(paths['ep17']) / 'freeze.json').read_text())
    out = []
    if old['vectors']['sentence'] != state['vectors']['vectors-sentence.npy']:
        out.append('the sentence vectors differ from the ep17 freeze')
    if any(old['pair_vectors'].get(f'ep17 {n}') != v for n, v in state['pair_vectors'].items()):
        out.append('the pair vectors differ from the ep17 freeze')
    return out


def freeze(paths) -> dict:
    target = Path(paths['out']) / 'freeze.json'
    if target.exists():
        raise SystemExit('refused: freeze.json is there already; one freeze per run')
    state = _state(paths)
    if found := _faults(state, paths):
        raise SystemExit(f'refused: {"; ".join(found)}')
    record = state | {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    target.write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(paths) -> dict:
    target = Path(paths['out']) / 'freeze.json'
    if not target.exists():
        raise SystemExit('refused: no freeze.json; run freeze first')
    record, state = json.loads(target.read_text(encoding='utf-8')), _state(paths)
    wrong = [f'{k} differs from freeze.json' for k, v in state.items() if record.get(k) != v] + _faults(state, paths)
    if wrong:
        raise SystemExit(f'refused: {"; ".join(wrong)}')
    return record


# --- the run ----------------------------------------------------------------------------------------

def negation(units, keep) -> np.ndarray:
    """Negation per kept sentence; one streamed pass, no text kept."""
    got = [bool(ev.NEGATION.search(u['text'])) for i, u in enumerate(ec.read_jsonl(Path(units) / f'units-{dims.UNIT}.jsonl'))
           if keep[i]]
    return np.array(got)


def run(paths) -> dict:
    record = check_freeze(paths)
    began = time.perf_counter()
    nums = dims.load_numbers(paths['units'], (dims.LEXICON,))
    keep = nums['keep']
    axes = dims.axes_of(nums, dims.LEXICON)
    marks = {d: {k: axes[d][k] for k in ('high', 'low', 'marked', 'free')} for d in dims.JUDGED}
    marks[ep.GENERAL]['free'] = ~axes[ep.GENERAL]['marked']  # its wide family, the past auxiliaries, is a named rival
    past = nums['wide'][dims.LEXICON][keep, dims.DIMS.index(ep.GENERAL)]
    features = {'past auxiliary': past, 'negation': negation(paths['units'], keep)}
    doc, words = nums['doc'][keep], nums['words'][keep]
    draws = es.document_draws(json.loads((Path(paths['units']) / 'units.json').read_text())['documents'], RULE['draws'], RULE['seed'])
    pv = dims.PairVectors(paths['ep17'])
    scores = {}
    for name, which in (('ep21', {'length': True}), ('all_writers', {'length': True, 'writers': 'all'})):
        rows = dims.pair_rows('ep17', **which)
        unit = np.stack([ed.direction(pv.diffs(rows[d])) for d in dims.JUDGED])
        scores[name] = dict(zip(dims.JUDGED, dims.project(paths['vectors'], dims.UNIT, unit, keep).astype(float).T))
    out = {'freeze_sha256': ec.sha256(Path(paths['out']) / 'freeze.json'), 'frozen_at': record['frozen_at'],
           'kept': int(keep.sum()), 'documents': int(draws.shape[1]),
           'groups': {f'{d} {p}': int(marks[d][p].sum()) for d in dims.JUDGED for p in ('high', 'low')}
           | {k: int(v.sum()) for k, v in features.items()}, 'variants': {}}
    for v in RULE['variants']:
        data = {'scores': scores['all_writers' if v == 'all_writers' else 'ep21'], 'marks': marks, 'features': features,
                'doc': doc, 'words': words}
        out['variants'][v] = rule_table(**variant_inputs('frozen' if v == 'all_writers' else v, data), draws=draws)
        print(v, {d: x['answer'] for d, x in out['variants'][v].items()}, flush=True)
    frozen = {d: x['answer'] for d, x in out['variants']['frozen'].items()}
    out['flips'] = {d: [v for v, t in out['variants'].items() if t[d]['answer'] != frozen[d]] for d in dims.JUDGED}
    out['seconds'] = round(time.perf_counter() - began)
    out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    out['peak_vectors_held'] = dims.BLOCK
    (Path(paths['out']) / 'run.json').write_text(json.dumps(out, indent=1, allow_nan=False), encoding='utf-8')
    return out


def table(out) -> str:
    """The variant table as Markdown: column and row margin (interval) and the answer, per judged dimension."""
    names = {ep.FRAME: 'Frame', ep.GENERAL: 'General', ep.PRESCRIPTIVE: 'Obligation', ep.HEDGED: 'Hedged'}
    lines = []
    for d in dims.JUDGED:
        lines += ['', f'{names[d]}', '', '| Variant | Column | Largest rival (col) | Row | Largest (row) | Answer |', '|---|---|---|---|---|---|']
        for v, per in out['variants'].items():
            x = per[d]
            if x['column'] is None:
                lines.append(f'| {v} | - | - | - | - | {x["answer"]} |')
                continue
            c, r = x['column'], x['row']
            lines.append(f"| {v} | {c['value']:.3f} ({c['ci'][0]:.3f} to {c['ci'][1]:.3f}) | {c['other']} | "
                         f"{r['value']:.3f} ({r['ci'][0]:.3f} to {r['ci'][1]:.3f}) | {r['other']} | {x['answer']} |")
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('freeze', 'run'))
    for name in PATHS:
        ap.add_argument(f'--{name}', type=Path, required=True)
    args = ap.parse_args(argv)
    paths = {n: getattr(args, n) for n in PATHS}
    if args.cmd == 'freeze':
        print(json.dumps(freeze(paths)['code'], indent=1))
    else:
        print(table(run(paths)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
