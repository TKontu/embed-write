"""The frozen dimension run ep30 on frame version 3 (EP-30; D-023, D-026, D-027, D-028). LLM-built numbers.

Callers, its own command line (experiment code, no flag; nothing here is used by product code)::

    python -m experiments.epistemic_run_v3 old-freezes --root ROOT --model-dir M   (exit 1: an old freeze does not check)
    python -m experiments.epistemic_run_v3 freeze      --root ROOT --model-dir M   (writes ROOT/epistemic-dims/ep30/freeze.json)
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 python -m experiments.epistemic_run_v3 run --root ROOT --model-dir M

``ROOT`` is the private output folder. Read only: the version-3 frame and units (``epistemic-corpus-v3``), their vectors
(``epistemic-dims/v3-vectors``, checked by ``experiments.epistemic_vectors_v3``), and the folders of runs ep17 (pair vectors,
freeze), ep21 (metrics) and ep27 (freeze, run). Written: ``epistemic-dims/ep30/`` only.

No new pairs and no new directions: the directions are those of the stored ep17 pair vectors, set ep21 (headline writers, pairs of
15 to 30 words). The judged set is ep21's (``epistemic_dims.JUDGED``); stance and inferred are reported, not judged. The
distinctness rule is ``epistemic_distinct.RULE``, imported and refused when it differs from the ep27 freeze. Every score goes
through the projection step of EP-24 (``epistemic_projection``); beside every window figure stands the same figure on the mean of
the member sentences' scores, material above ``BOUND``.

``old_freezes`` reports two parts per old freeze (ep17, ep21, ep27): its recorded data hashes (inputs and published outputs)
against the files now, and its code drift, listed, with what was not already drifted at the bases ``BASES``.

Memory: unit texts are streamed (``epistemic_dims.load_numbers``, ``load_windows``, the negation pass); vectors are memory-mapped
and projected in blocks of ``epistemic_projection.BLOCK`` (8192) rows, the most held at once; per unit only numbers are held.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_directions as ed
from experiments import epistemic_distinct as distinct
from experiments import epistemic_pairs as ep
from experiments import epistemic_projection as pj
from experiments import epistemic_stats as es

HERE = Path(__file__).resolve().parent
RUN = 'ep30'
FRAME_V3_SHA256 = 'cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab'  # frame.jsonl of frame version 3 (EP-22)
BOUND = dims.UNIT_MARGIN  # a window figure differs materially from its member mean above this
JUDGED, REPORTED = dims.JUDGED, (ep.STANCE, ep.INFERRED)
WINDOW_FIGURES = ('pole_auc', 'agreement', 'marked_agreement')
BASES = ('74ef3a3', '28e1024')
OLD = ('ep17', 'ep21', 'ep27')
EXPECTED_ANSWERS = {ep.FRAME: 'distinct', ep.GENERAL: 'distinct', ep.PRESCRIPTIVE: 'not distinct', ep.HEDGED: 'not distinct'}
POLE_TOLERANCE = 0.01
EXPECTED = {
    'why': '127 of 40,791 sentences are new in frame version 3; the rest keep their version-2 vectors byte for byte.',
    'rule': 'The frozen variant gives the answers of ep27: frame distinct, general distinct, obligation not distinct, hedged '
            'not distinct.',
    'poles': f'Each judged pole AUC inside documents within {POLE_TOLERANCE} of ep21 (frame high, general high and low, '
             'obligation high, hedged high).',
    'windows': f'Pole AUC of windows within {BOUND} of its member mean for every judged dimension, as in ep21. Window agreement '
               'and marked-only agreement beside their member means: no expectation, first measured here.',
}
DEFINITIONS = {
    'scores': 'Raw dot product of a stored vector with a unit direction (mean of the ep17 pair differences, set ep21), through '
              'epistemic_projection.project_sentence_direction; vectors and directions of one encoding identity.',
    'poles': 'epistemic_dims.pole_report on the deduplicated version-3 sentences, lexicon 6 markers, 1000 document resamples, seed 313.',
    'rule': 'epistemic_distinct.RULE and its variants, unchanged, on the version-3 sentences.',
    'windows': 'Sentences and windows of two and three that all types cover (epistemic_dims.common_units). Per window type and '
               'judged dimension: pole_auc (high-marked against marker-free, inside documents), agreement (Spearman of the '
               'marker score and the score), marked_agreement (the same over marked units only), each on the window scores and '
               f'on the mean of the member sentences\' scores; material when they differ by more than {BOUND}.',
}


# --- old freezes ------------------------------------------------------------------------------------

def split_check(record: dict, state: dict, code_keys, faults=(), code_faults=()) -> dict:
    """Two parts of one old freeze: ``data``, recorded data fields that differ now (with consistency faults of the data),
    and ``code``, the code drift. ``code_keys``: fields that hash or derive from tracked code."""
    data, code = [], []
    for k in [*(k for k in state if k != 'frozen_at'), *(k for k in record if k not in state and k != 'frozen_at')]:
        a, b = record.get(k), state.get(k)
        if a == b:
            continue
        items = sorted(i for i in {*(a or {}), *(b or {})} if (a or {}).get(i) != (b or {}).get(i)) \
            if isinstance(a or {}, dict) and isinstance(b or {}, dict) else [None]
        (code if k in code_keys else data).extend(k if i is None else f'{k}: {i}' for i in items)
    return {'data': data + [f for f in faults if f not in code_faults], 'code': code + [f for f in faults if f in code_faults]}


def drifted_at(name: str, recorded: str, bases=BASES) -> list[str]:
    """Bases at which the tracked file ``name`` already differed from its recorded hash."""
    out = []
    for base in bases:
        got = subprocess.run(['git', 'show', f'{base}:{name}'], cwd=HERE.parent, capture_output=True)
        if got.returncode or hashlib.sha256(got.stdout).hexdigest() != recorded:
            out.append(base)
    return out


# Code drift found at base 28e1024 that is not a file (code-derived fields and checks), per freeze.
KNOWN_DRIFT = {
    'ep17': {'definitions: blind_question', 'definitions: blind_reading', 'definitions: cancelled_hits', 'definitions: coverage_free',
             'definitions: distinct', 'definitions: groups', 'definitions: half_directions', 'definitions: judged',
             'definitions: left_out', 'definitions: length', 'definitions: length_matched', 'definitions: modal_table',
             'definitions: particular_control', 'definitions: poles', 'definitions: sets', 'definitions: status',
             'definitions: two_rules', 'definitions: unit_comparison',
             'headline-pairs differs from the pairs that the judged directions use'},
    'ep21': set(), 'ep27': set()}
HEADLINE_FAULT = 'headline-pairs differs from the pairs that the judged directions use'


def old_paths(root) -> dict[str, dict]:
    root = Path(root)
    e, c = root / 'epistemic-dims', root / 'epistemic-corpus-v2'
    v2 = {'units': c / 'units', 'vectors': e / 'v2-vectors', 'frame': c / 'frame.jsonl', 'bounds': c / 'bounds.json'}
    return {'ep17': v2 | {'out': e / 'ep17', 'published': e / 'ep11', 'pair_vectors': [e / 'r313', e / 'ep15', e / 'ep17'],
                         'raw': [e / 'ep17' / 'raw']},
            'ep21': v2 | {'out': e / 'ep21', 'published': e / 'ep17', 'pair_vectors': [e / 'ep17'], 'raw': [e / 'ep17' / 'raw']},
            'ep27': {'out': e / 'ep27', 'units': v2['units'], 'vectors': v2['vectors'], 'ep17': e / 'ep17'}}


def old_freezes(root, model_dir) -> dict[str, dict]:
    """{freeze: {'data': differing data fields, 'code': code drift, 'undisclosed': drift not already there at ``BASES``}}."""
    out = {}
    for name, paths in old_paths(root).items():
        record = json.loads((Path(paths['out']) / 'freeze.json').read_text())
        if name == 'ep27':
            state = distinct._state(paths)
            got = split_check(record, state, ('code',), distinct._faults(state, paths))
            files = 'code'
        else:
            paths = paths | {'model_dir': model_dir}
            state = dims._state(paths)
            got = split_check(record, state, ('files', 'definitions'), dims._faults(state, paths), (HEADLINE_FAULT,))
            files = 'files'
        out[name] = got | {'undisclosed': undisclosed(name, got['code'], files, record[files])}
    return out


def undisclosed(name, code, files, recorded) -> list[str]:
    """Code drift of freeze ``name`` that was not already there at ``BASES``: a file whose hash at every base equals its
    recorded hash, or a code-derived field not in ``KNOWN_DRIFT``. ``files``: the field of file hashes, ``recorded``: its value."""
    out = []
    for item in code:
        if item.startswith(f'{files}: '):
            path = item.removeprefix(f'{files}: ')
            if not drifted_at(path, recorded.get(path, '')):
                out.append(item)
        elif item not in KNOWN_DRIFT[name]:
            out.append(item)
    return out


def old_freezes_check(result) -> bool:
    return all(not r['data'] and not r['undisclosed'] for r in result.values())


# --- freeze -----------------------------------------------------------------------------------------

def paths_of(root, model_dir) -> dict:
    root = Path(root)
    e, c = root / 'epistemic-dims', root / 'epistemic-corpus-v3'
    return {'out': e / RUN, 'units': c / 'units', 'vectors': e / 'v3-vectors', 'frame': c / 'frame.jsonl',
            'ep17': e / 'ep17', 'ep21': e / 'ep21', 'ep27': e / 'ep27', 'model_dir': Path(model_dir), 'root': root}


def code_files() -> dict[str, str]:
    mine = [HERE / f'epistemic_{n}.py' for n in ('run_v3', 'projection', 'vectors_v3', 'frame_v3', 'reuse')]
    return distinct.code_files() | {str(p.relative_to(HERE.parent)): ec.sha256(p) for p in mine}


def _rows_key(**which) -> str:
    """Hash of the pair rows themselves (ep27's key hashed the dimension names only)."""
    return dims._key(dims._lines([r for rows in dims.pair_rows('ep17', **which).values() for r in rows]))


def state(paths) -> dict:
    units, vectors, ep17 = (Path(paths[k]) for k in ('units', 'vectors', 'ep17'))
    version, stats = dims._frame(paths)
    check, words = vectors / 'check.txt', Path(paths['frame']).parent / 'words.txt'
    return {
        'frame_version': version, 'frame_code': {n: ec.sha256(p) for n, p in dims.FRAME_CODE.items()},
        'word_list_sha256': ec.sha256(words) if words.exists() else None,
        'frame_builder_sha256': ec.sha256(dims.BUILDERS.get(version, dims.BUILDER)), 'frame_sha256': ec.sha256(paths['frame']),
        'frame_stats': {k: v for k, v in stats.items() if k in ('rules', 'code_sha256', 'frame_sha256', 'kept', 'files_sha256')}
        | {'words_sha256': stats.get('inputs_sha256', {}).get('words')},
        'units': json.loads((units / 'units.json').read_text()),
        'unit_files': {k: ec.sha256(units / f'units-{k}.jsonl') for k in dims.KINDS},
        'vectors': {k: ec.sha256(vectors / f'vectors-{k}.npy') for k in dims.KINDS},
        'vector_marks': {k: json.loads((vectors / f'vectors-{k}.json').read_text()) for k in dims.KINDS},
        'vector_check': json.loads(check.read_text()) if check.exists() else None,
        'pair_vectors': {n: ec.sha256(ep17 / n) for n in ('pair-vectors.npy', 'pair-vectors.json')},
        'pair_vectors_model': json.loads((ep17 / 'pair-vectors.json').read_text()).get('model_sha256'),
        'ep17_pair_record': {n: json.loads((ep17 / 'freeze.json').read_text())['pair_vectors'].get(f'{ep17.name} {n}')
                             for n in ('pair-vectors.npy', 'pair-vectors.json')},
        'pairs': {'ep21': _rows_key(length=True), 'all_writers': _rows_key(length=True, writers='all')},
        'old': {'ep17_freeze': ec.sha256(ep17 / 'freeze.json'), 'ep21_metrics': ec.sha256(Path(paths['ep21']) / 'metrics.json'),
                'ep27_freeze': ec.sha256(Path(paths['ep27']) / 'freeze.json'), 'ep27_run': ec.sha256(Path(paths['ep27']) / 'run.json')},
        'ep27_rule': json.loads((Path(paths['ep27']) / 'freeze.json').read_text())['rule'],
        'rule': distinct.RULE, 'code': code_files(), 'model_sha256': dims.model_files(paths['model_dir']),
        'units_definition': dims.definitions(version)['units'], 'definitions': DEFINITIONS, 'expected': EXPECTED,
        'expected_answers': EXPECTED_ANSWERS, 'pole_tolerance': POLE_TOLERANCE, 'bound': BOUND,
        'judged': list(JUDGED), 'reported': list(REPORTED), 'seeds': {'draws': distinct.RULE['draws'], 'seed': distinct.RULE['seed']}}


def faults(s: dict, frame_sha256: str = FRAME_V3_SHA256) -> list[str]:
    """Why ``s`` may not be frozen or run as ep30; empty when it may."""
    out = []
    if s['frame_version'] != 3:
        out.append(f'frame version {s["frame_version"]}; ep30 runs on frame version 3 only')
    if s['frame_sha256'] != frame_sha256:
        out.append('the frame is not the frame of version 3 that ep30 is pinned to')
    fs = s['frame_stats']
    out += [f'{n} differs from the frame build' for n, sha in s['frame_code'].items() if (fs.get('files_sha256') or {}).get(n) != sha]
    out += [f'the {what} differs from its record' for what, a, b in (
        ('word list', s['word_list_sha256'], fs.get('words_sha256')), ('frame builder', s['frame_builder_sha256'], fs.get('code_sha256')),
        ('frame', s['frame_sha256'], fs.get('frame_sha256')), ('frame of the units', s['frame_sha256'], s['units'].get('frame_sha256')))
        if a != b]
    for k in dims.KINDS:
        mark = s['vector_marks'][k]
        out += [f'{k} {what}' for what, a, b in (
            ('units differ from units.json', s['unit_files'][k], s['units']['units_sha256'][k]),
            ('vectors belong to other units', mark.get('units_sha256'), s['unit_files'][k]),
            ('vectors are not complete', mark.get('done'), s['units']['units'][k]),
            ('vectors differ from their mark', mark.get('vectors_sha256'), s['vectors'][k]),
            ('vectors come from other model files', mark.get('model_sha256'), s['model_sha256'])) if a != b]
    if not s['vector_check'] or not all(s['vector_check'].get(k, {}).get('passed') for k in dims.KINDS):
        out.append('the vector check (check.txt of epistemic_vectors_v3) is missing or did not pass')
    if s['ep17_pair_record'] != s['pair_vectors'] or s['pair_vectors_model'] != s['model_sha256']:
        out.append('the pair vectors differ from the ep17 freeze, or come from other model files')
    if s['ep27_rule'] != s['rule']:
        out.append('the rule differs from the rule of the ep27 freeze')
    return out


def freeze(paths, frame_sha256: str = FRAME_V3_SHA256) -> dict:
    target = Path(paths['out']) / 'freeze.json'
    if target.exists():
        raise SystemExit('refused: freeze.json is there already; one freeze per run')
    s = state(paths)
    if found := faults(s, frame_sha256):
        raise SystemExit(f'refused: {"; ".join(found)}')
    record = s | {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(paths, frame_sha256: str = FRAME_V3_SHA256) -> dict:
    target = Path(paths['out']) / 'freeze.json'
    if not target.exists():
        raise SystemExit('refused: no freeze.json; run freeze first')
    record, s = json.loads(target.read_text(encoding='utf-8')), state(paths)
    wrong = [f'{k} differs from freeze.json' for k, v in s.items() if record.get(k) != v] + faults(s, frame_sha256)
    if wrong:
        raise SystemExit(f'refused: {"; ".join(wrong)}')
    return record


# --- the run ----------------------------------------------------------------------------------------

def encoding(model_sha256: dict, dimensions: int, dtype: str) -> dict:
    """Encoding identity of the stored bge-m3 vectors (``epistemic_corpus.bge_m3``): one for every unit kind."""
    return {'model_sha256': model_sha256, 'tokenizer': 'tokenizer.json of the model files', 'prefix': '', 'pooling': 'cls',
            'normalization': 'l2', 'dimensions': dimensions, 'dtype': dtype, 'unit_kind': None}


def directions(ep17, which, names) -> dict[str, np.ndarray]:
    pv, rows = dims.PairVectors(ep17), dims.pair_rows('ep17', **which)
    return {d: ed.direction(pv.diffs(rows[d])) for d in names}


def scores(vectors, kind, dirs, vector_model, direction_model) -> dict[str, np.ndarray]:
    """{dimension: score of every unit of ``kind``}, through the projection step of EP-24."""
    store = np.load(Path(vectors) / f'vectors-{kind}.npy', mmap_mode='r')
    enc = encoding(vector_model, store.shape[1], str(store.dtype))
    denc = encoding(direction_model, store.shape[1], str(store.dtype))
    return {d: pj.project_sentence_direction(store, v, unit_kind=kind, encoding=enc, direction_encoding=denc).astype(float)
            for d, v in dirs.items()}


def window_rows(window_scores, sentence_scores, members, mask, axis, doc, draws, kind) -> dict:
    """{figure: window figure, member-mean figure, difference, material} for one window type and dimension.

    ``window_scores``: every window of ``kind``; ``members``: their sentence rows into ``sentence_scores`` (every sentence);
    ``mask``: the windows compared; ``axis``: marker groups and score of the masked windows; ``doc``: their documents."""
    marked = axis['marked']
    figure = {'pole_auc': lambda x: es.within_auc(x[mask], axis['high'], axis['free'], doc, draws)[0],
              'agreement': lambda x: es.spearman(axis['m'], x[mask]),
              'marked_agreement': lambda x: es.spearman(axis['m'][marked], x[mask][marked])}
    out = {}
    for name in WINDOW_FIGURES:
        try:
            out[name] = pj.compare_window_figure(window_scores, sentence_scores, iter(members), unit_kind=kind,
                                                 figure=figure[name], bound=BOUND)
        except ValueError as exc:
            out[name] = {'undefined': str(exc)}
    return out


def sentence_rows(score, mask, axis, doc, draws) -> dict:
    """The same figures on sentences, which are their own member mean."""
    marked = axis['marked']
    return {'pole_auc': es.within_auc(score[mask], axis['high'], axis['free'], doc, draws)[0],
            'agreement': es.spearman(axis['m'], score[mask]),
            'marked_agreement': es.spearman(axis['m'][marked], score[mask][marked])}


def window_figures(units, vectors, nums, sentence, vector_model, direction_model, dirs, draws) -> dict:
    wnums = {k: nums if k == dims.UNIT else dims.load_windows(units, k, nums) for k in dims.KINDS}
    masks = dims.common_units(wnums)
    out = {'units_compared': {k: int(v.sum()) for k, v in masks.items()}, 'units_all': {k: len(v) for k, v in masks.items()}}
    for kind in dims.KINDS:
        part = wnums[kind] | {'keep': masks[kind]}
        axes, doc = dims.axes_of(part, dims.LEXICON), part['doc'][masks[kind]]
        if kind == dims.UNIT:
            out[kind] = {d: sentence_rows(sentence[d], masks[kind], axes[d], doc, draws) for d in dirs}
            continue
        got = scores(vectors, kind, dirs, vector_model, direction_model)
        out[kind] = {d: window_rows(got[d], sentence[d], wnums[kind]['members'], masks[kind], axes[d], doc, draws, kind)
                     for d in dirs}
        print('windows', kind, flush=True)
    return out


def rule_variants(units, nums, axes, keep, sc, sc_all, documents) -> dict:
    """The ep27 rule and its variants, set up as in ``epistemic_distinct.run``."""
    marks = {d: {k: axes[d][k] for k in ('high', 'low', 'marked', 'free')} for d in JUDGED}
    marks[ep.GENERAL]['free'] = ~axes[ep.GENERAL]['marked']
    past = nums['wide'][dims.LEXICON][keep, dims.DIMS.index(ep.GENERAL)]
    features = {'past auxiliary': past, 'negation': distinct.negation(units, keep)}
    doc, words = nums['doc'][keep], nums['words'][keep]
    draws = es.document_draws(documents, distinct.RULE['draws'], distinct.RULE['seed'])
    out = {'kept': int(keep.sum()), 'groups': {f'{d} {p}': int(marks[d][p].sum()) for d in JUDGED for p in ('high', 'low')}
           | {k: int(v.sum()) for k, v in features.items()}, 'variants': {}}
    for v in distinct.RULE['variants']:
        data = {'scores': sc_all if v == 'all_writers' else sc, 'marks': marks, 'features': features, 'doc': doc, 'words': words}
        out['variants'][v] = distinct.rule_table(**distinct.variant_inputs('frozen' if v == 'all_writers' else v, data), draws=draws)
        print(v, {d: x['answer'] for d, x in out['variants'][v].items()}, flush=True)
    frozen = {d: x['answer'] for d, x in out['variants']['frozen'].items()}
    out['flips'] = {d: [v for v, t in out['variants'].items() if t[d]['answer'] != frozen[d]] for d in JUDGED}
    return out


def _sub(a, b):
    return None if a is None or b is None else round(a - b, 4)


def against(out, ep21, ep27) -> dict:
    """Change per judged dimension against ep21 (poles, windows) and ep27 (the rule); ``None`` where one side is missing."""
    old_dims = ep21.get('sets', {}).get('ep21', {}).get('dimensions', {})
    poles = {}
    for d in [*JUDGED, *REPORTED]:
        poles[d] = {}
        for k in ('high_vs_free', 'free_vs_low'):
            now = (out['poles'][d].get(k) or {}).get('within_document')
            then = ((old_dims.get(d, {}).get('poles') or {}).get(k) or {}).get('within_document')
            poles[d][k] = {'ep30': now, 'ep21': then, 'change': _sub(now, then)}
    rule = {}
    for v, per in out['rule']['variants'].items():
        rule[v] = {}
        for d in JUDGED:
            old = ep27.get('variants', {}).get(v, {}).get(d, {})
            x = per[d]
            rule[v][d] = {'ep30': x['answer'], 'ep27': old.get('answer'), **{
                f'{side}_change': _sub((x[side] or {}).get('value'), (old.get(side) or {}).get('value')) for side in ('column', 'row')}}
    windows = {}
    old_units = ep21.get('unit_comparison', {}).get('dimensions', {})
    for kind in ('window2', 'window3'):
        windows[kind] = {}
        for d in JUDGED:
            then, now = old_units.get(kind, {}).get(d, {}), out['windows'][kind][d]
            pole, agree, marked = (now[f] for f in WINDOW_FIGURES)
            windows[kind][d] = {
                'pole_auc': _sub(pole.get('window_figure'), then.get('pole_auc')),
                'pole_auc_member_mean': _sub(pole.get('member_mean_figure'), then.get('control_pole_auc')),
                'agreement': _sub(agree.get('window_figure'), then.get('agreement')),
                'marked_agreement': _sub(marked.get('window_figure'), then.get('marked_agreement'))}
    return {'poles': poles, 'rule': rule, 'windows': windows}


def as_expected(out) -> dict:
    """The run against ``EXPECTED``, per judged dimension."""
    res = {}
    for d in JUDGED:
        answer = out['rule']['variants']['frozen'][d]['answer']
        changes = [c['change'] for k, c in out['against']['poles'][d].items()
                   if c['change'] is not None and (k == 'high_vs_free' or d == ep.GENERAL)]
        windows = [out['windows'][k][d]['pole_auc'].get('material') for k in ('window2', 'window3')]
        res[d] = {'answer': answer == EXPECTED_ANSWERS[d],
                  'poles': bool(changes) and all(abs(c) <= POLE_TOLERANCE for c in changes),
                  'window_pole_auc': all(m is False for m in windows)}
    return res


def run(paths, frame_sha256: str = FRAME_V3_SHA256) -> dict:
    target = Path(paths['out']) / 'run.json'
    if target.exists():
        raise SystemExit('refused: run.json is there already; one run per freeze')
    record = check_freeze(paths, frame_sha256)
    began = time.perf_counter()
    units, vectors, ep17 = paths['units'], paths['vectors'], paths['ep17']
    nums = dims.load_numbers(units, (dims.LEXICON,))
    keep = nums['keep']
    axes = dims.axes_of(nums, dims.LEXICON)
    documents = record['units']['documents']
    draws = es.document_draws(documents, distinct.RULE['draws'], distinct.RULE['seed'])
    vector_model, direction_model = record['vector_marks'][dims.UNIT]['model_sha256'], record['pair_vectors_model']
    dirs = directions(ep17, {'length': True}, [*JUDGED, *REPORTED])
    sentence = scores(vectors, dims.UNIT, dirs, vector_model, direction_model)
    sentence_all = scores(vectors, dims.UNIT, directions(ep17, {'length': True, 'writers': 'all'}, JUDGED),
                          vector_model, direction_model)
    out = {'freeze_sha256': ec.sha256(Path(paths['out']) / 'freeze.json'), 'frozen_at': record['frozen_at'],
           'sentences': len(keep), 'kept': int(keep.sum()), 'documents': documents,
           'pairs': {d: len(dims.pair_rows('ep17', length=True)[d]) for d in dirs}}
    out['poles'] = {d: dims.pole_report(axes[d], sentence[d][keep], nums, draws) for d in dirs}
    print('poles', flush=True)
    out['rule'] = rule_variants(units, nums, axes, keep, {d: sentence[d][keep] for d in JUDGED},
                                {d: s[keep] for d, s in sentence_all.items()}, documents)
    out['windows'] = window_figures(units, vectors, nums, sentence, vector_model, direction_model,
                                    {d: dirs[d] for d in JUDGED}, draws)
    out = dims.clean(out)
    ep21 = json.loads((Path(paths['ep21']) / 'metrics.json').read_text())
    ep27 = json.loads((Path(paths['ep27']) / 'run.json').read_text())
    out['against'] = against(out, ep21, dims.clean(ep27))
    out['as_expected'] = as_expected(out)
    out['seconds'] = round(time.perf_counter() - began)
    out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    out['peak_vectors_held'] = pj.BLOCK
    target.write_text(json.dumps(out, indent=1, allow_nan=False), encoding='utf-8')
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('old-freezes', 'freeze', 'run'))
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'old-freezes':
        result = old_freezes(args.root, args.model_dir)
        print(json.dumps(result, indent=1))
        return 0 if old_freezes_check(result) else 1
    paths = paths_of(args.root, args.model_dir)
    if args.cmd == 'freeze':
        record = freeze(paths)
        print(json.dumps({k: record[k] for k in ('frame_version', 'frame_sha256', 'vectors', 'code', 'expected', 'seeds', 'frozen_at')},
                         indent=1))
    else:
        out = run(paths)
        print(json.dumps({k: out[k] for k in ('as_expected', 'seconds', 'peak_rss_mb')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
