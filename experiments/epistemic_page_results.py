"""The results file the operator page reads, from the frozen version-3 runs ep30 and ep32 (EP-33; second write EP-35, results
version 4; D-023, D-028, D-029).
LLM-built numbers; no expert judgment.

Caller, its own command line (experiment code, no flag); its file is read by ``service.review_dimensions`` (results version 4)::

    python -m experiments.epistemic_page_results freeze --root ROOT --out OUT   (writes OUT/freeze.json; refuses if one is there)
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m experiments.epistemic_page_results write --root ROOT --out OUT

``ROOT`` is the private output folder; read only: the version-3 frame and units (``epistemic-corpus-v3``), the stored sentence
vectors (``epistemic-dims/v3-vectors``), the ep17 pair vectors and the folders of runs ep30 and ep32. ``OUT`` gets
``freeze.json``, then ``results.json`` and ``write.json`` (time and memory), once.

Figures are copied from ep32's ``run.json`` (T1 raw with interval and group size, the lowest T1 figure under a rival with the
rival's name and form, the T2 answer), never recomputed; the module only checks that its own groups and scores are those of ep32
(group sizes, reference size, and the point figure of T1 to ``SAME``). T3 and T4 come from the tracked file ``TESTS``. No window
figure is used: the check D-028 puts beside them failed in ep30.

The directions are those of ep30 and ep32 (``epistemic_run_v3.directions`` on the ep17 pair vectors, set ep21), scored through
``epistemic_run_v3.scores``. "The direction agrees" is the provisional level ``LEVEL``, fixed in the freeze before any example is
drawn; the examples are the seeded sample of ``SAMPLE``.

Memory: unit texts and the frame are streamed (``epistemic_dims.load_numbers``, the negation pass, one family pass, one text
pass for the drawn rows); vectors are memory-mapped and projected in blocks of 8192 rows; per sentence only numbers are held.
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
from experiments import epistemic_distinct as distinct
from experiments import epistemic_examples as ex
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_run_v3 as rv
from experiments import epistemic_stats as es

HERE = Path(__file__).resolve().parent
TESTS = HERE / 'data' / 'epistemic_page_tests_v3.json'
EXAMPLE = HERE / 'data' / 'epistemic_results_v3_example.json'
RUN = 'page-r313-2'  # EP-35, the second write; the first (page-r313, version 3) came from commit ef3c5ec of this file
VERSION = 4  # results version 3 with T4 "not decided" allowed (service.review_dimensions.V4_TESTS)
STATES = ('passed', 'failed', 'open', 'not decided')
SHOWN = (ep.GENERAL, ep.FRAME)
WORD_LISTS = (ep.PRESCRIPTIVE, ep.HEDGED)
PARKED = (ep.STANCE, ep.INFERRED)
NAMES = {ep.GENERAL: ('General vs particular', 'general: about a kind of thing, or what holds as a rule',
                      'particular: about one occasion or one thing'),
         ep.FRAME: ('Attribution frame', 'attributed: the statement is framed as coming from a source', 'not framed'),
         ep.PRESCRIPTIVE: ('Obligation wording', None, None), ep.HEDGED: ('Hedging wording', None, None),
         ep.STANCE: ('Stance (another\'s vs own)', None, None), ep.INFERRED: ('Inferred vs observed', None, None)}
DEFINITIONS = {
    ep.GENERAL: 'Shown as a detector only: a sentence counts when one of the general marker families fires and the learned '
                'direction agrees. Nothing is claimed about sentences without a marker.',
    ep.FRAME: 'Shown as a detector only: a sentence counts when one of the attribution marker families fires and the learned '
              'direction agrees. Nothing is claimed about sentences without a marker.'}
SAME = 0.0005  # the point T1 figure from this module's scores must equal ep32's to this
SEED = 20261206
LEVEL = {
    'rule': 'The direction agrees when the sentence\'s score is at or above the median score of the reference sentences of the '
            'same document (marker-free and without a past auxiliary or a negation; the one reference of tests T1 and T2). A document without a reference sentence '
            'gives no level; its marked sentences are not in the detector\'s set and are not drawn.',
    'provisional': True, 'confirmed_in': 'EP-06',
    'note': 'Provisional: to be confirmed or changed in EP-06.'}
SAMPLE = {
    'seed': SEED, 'agrees': 12, 'disagrees': 6, 'per_document': 2,
    'rule': 'Per shown dimension, in the order general, frame: a seeded random order of the candidates (numpy default_rng '
            'with [seed, dimension number, group number]); then rounds over the marker families of the dimension\'s high pole '
            'in lexicon order, each round taking the next candidate that carries that family, from a document with fewer than '
            'per_document sentences drawn in the group, and not drawn before on the page. Candidates: kept sentences of the '
            'marked (high) group that are neither conversion debris nor non-sentences (epistemic_examples); "agrees": at or '
            'above the level; "disagrees": below a defined level. Not the extremes: scores play no part in the order.'}
READ_AS = {'passed': 'passed', 'failed': 'failed', 'open': 'is open', 'not decided': 'is not decided'}


def outcome_reason(res: str, tests: dict) -> str:
    """The outcome's reason, naming T3 and T4 as they stand in ``tests`` (one dimension of ``tests_input``)."""
    t4 = f'T4 {READ_AS[tests["t4"]["state"]]}'
    if res == 'score':
        return f'T1, T2 and T3 pass; {t4}.'
    return (f'T1 and T2 pass; T3 {READ_AS[tests["t3"]["state"]]} and {t4}, so it is used only where a marker fires and the '
            'direction agrees.')


# --- pure parts -------------------------------------------------------------------------------------

def copy_figures(ep32_run: dict, d: str) -> dict:
    """T1 raw, the lowest T1 figure under a rival (name and form) and the T2 answer of ``d``, copied from ep32's run.json."""
    t1, t2 = ep32_run['t1'][d], ep32_run['t2'][d]
    forms = [(f['auc'], name, form) for name, r in t1['rivals'].items() for form in ('matched', 'removed')
             if (f := r.get(form)) and f.get('auc') is not None]
    low = min(forms, key=lambda x: x[0]) if forms else (None, None, None)
    raw = {k: t1['raw'][k] for k in ('auc', 'ci', 'n', 'n_reference')}
    return {'t1': {'raw': raw, 'lowest_rival': {'auc': low[0], 'rival': low[1], 'form': low[2]}, 'pass': bool(t1['pass'])},
            't2': {'pass': bool(t2['pass']), 'answer': t2['frozen'], 'not_distinct_in': list(t2['not_distinct']),
                   'undecided_in': list(t2['undecided_or_too_few'])}}


def outcome(t1: bool, t2: bool, t3: str) -> str:
    """The D-029 outcome from the test answers (``t3``: 'passed', 'failed' or 'open')."""
    if not t1:
        return 'parked'
    if not t2:
        return 'marker score only (word list)'
    return 'score' if t3 == 'passed' else 'detector'


def agrees(score, reference, doc) -> tuple[np.ndarray, np.ndarray]:
    """(agrees, level) per sentence: level is the median score of the reference sentences of its document (nan without one)."""
    level = np.full(len(score), np.nan)
    for d in np.unique(doc):
        at = doc == d
        ref = score[at & reference]
        if len(ref):
            level[at] = np.median(ref)
    with np.errstate(invalid='ignore'):
        return np.asarray(score >= level) & ~np.isnan(level), level


def _share(a, b) -> float | None:
    return round(a / b, 4) if b else None


def family_table(fam, names, group, agree) -> dict:
    """Per family: marked sentences of ``group`` carrying it, and how many of them the level removes; then all of ``group``."""
    out = []
    for j, name in enumerate(names):
        marked = group & fam[:, j]
        removed = int((marked & ~agree).sum())
        out.append({'family': name, 'marked': int(marked.sum()), 'removed': removed, 'removed_share': _share(removed, int(marked.sum()))})
    removed = int((group & ~agree).sum())
    return {'families': out, 'all': {'marked': int(group.sum()), 'removed': removed, 'removed_share': _share(removed, int(group.sum()))}}


def draw(pool, fam, doc, count: int, seed, taken: set) -> list[int]:
    """``SAMPLE['rule']`` for one group: rows of ``pool``, spread over the columns of ``fam``, at most
    ``SAMPLE['per_document']`` per document, none in ``taken``; the drawn rows are added to ``taken``."""
    order = [int(i) for i in np.random.default_rng(seed).permutation(np.flatnonzero(pool))]
    rows, per_doc = [], {}
    while len(rows) < count:
        before = len(rows)
        for j in range(fam.shape[1]):
            if len(rows) == count:
                break
            for i in order:
                if fam[i, j] and i not in taken and per_doc.get(int(doc[i]), 0) < SAMPLE['per_document']:
                    rows.append(i)
                    taken.add(i)
                    per_doc[int(doc[i])] = per_doc.get(int(doc[i]), 0) + 1
                    break
        if len(rows) == before:
            break
    return rows


def check(data: dict) -> dict:
    """Refuses (ValueError) a results file the page would refuse; the page builder's validator is the one check."""
    from service.review_dimensions import validate_v3
    return validate_v3(data)


def tests_input(path=TESTS) -> dict:
    """T3 and T4 of the shown dimensions, as given in the tracked input file."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    out = {}
    for d in SHOWN:
        out[d] = {}
        for t in ('t3', 't4'):
            x = data[d][t]
            if x['state'] not in STATES or not isinstance(x['basis'], str) or not x['basis'].strip():
                raise ValueError(f'{d} {t}: state or basis invalid')
            out[d][t] = {'state': x['state'], 'basis': x['basis']}
    return out


# --- freeze -----------------------------------------------------------------------------------------

def inputs_of(root) -> dict[str, Path]:
    root = Path(root)
    e, c = root / 'epistemic-dims', root / 'epistemic-corpus-v3'
    return {'ep30 freeze.json': e / 'ep30' / 'freeze.json', 'ep30 run.json': e / 'ep30' / 'run.json',
            'ep32 freeze.json': e / 'ep32' / 'freeze.json', 'ep32 run.json': e / 'ep32' / 'run.json',
            'units.json': c / 'units' / 'units.json', 'units-sentence.jsonl': c / 'units' / 'units-sentence.jsonl',
            'frame.jsonl': c / 'frame.jsonl', 'vectors-sentence.npy': e / 'v3-vectors' / 'vectors-sentence.npy',
            'vectors-sentence.json': e / 'v3-vectors' / 'vectors-sentence.json',
            'ep17 pair-vectors.npy': e / 'ep17' / 'pair-vectors.npy', 'ep17 pair-vectors.json': e / 'ep17' / 'pair-vectors.json',
            'lexicon': em.LEXICON, 'tests': TESTS}


def _state(inputs: dict) -> dict:
    code = {str(p.relative_to(HERE.parent)): ec.sha256(p) for p in (Path(__file__).resolve(), HERE / 'epistemic_run_v3.py',
                                                                    HERE / 'epistemic_dims.py', HERE / 'epistemic_markers.py',
                                                                    HERE / 'epistemic_distinct.py', HERE / 'epistemic_examples.py')}
    return {'inputs': {k: ec.sha256(p) for k, p in inputs.items()}, 'code': code, 'level': LEVEL, 'sample': SAMPLE,
            'shown': list(SHOWN), 'lexicon': dims.LEXICON, 'same': SAME}


def freeze_inputs(out, inputs) -> dict:
    target = Path(out) / 'freeze.json'
    if target.exists():
        raise SystemExit('refused: freeze.json is there already; one freeze per results file')
    record = _state(inputs) | {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(out, inputs) -> dict:
    target = Path(out) / 'freeze.json'
    if not target.exists():
        raise SystemExit('refused: no freeze.json; run freeze first')
    record, now = json.loads(target.read_text(encoding='utf-8')), json.loads(json.dumps(_state(inputs)))
    wrong = [f'{k} differs from freeze.json' for k, v in now.items() if record.get(k) != v]
    if wrong:
        raise SystemExit(f'refused: {"; ".join(wrong)}')
    return record


# --- the write --------------------------------------------------------------------------------------

def _high_families(d) -> list[str]:
    return [f['id'] for f in em.families(dims.LEXICON) if f['dimension'] == d and f['pole'] == 'high']


def _family_pass(units, keep, names) -> np.ndarray:
    """Per kept sentence, whether each family of ``names`` counts a match (lexicon 6); one streamed pass."""
    col = {n: j for j, n in enumerate(names)}
    out = np.zeros((int(keep.sum()), len(names)), bool)
    at = 0
    for i, u in enumerate(ec.read_jsonl(Path(units) / f'units-{dims.UNIT}.jsonl')):
        if keep[i]:
            for m in em.matches(u['text'], dims.LEXICON):
                if m['family'] in col:
                    out[at, col[m['family']]] = True
            at += 1
    return out


def _texts(units, frame, rows: set[int]) -> dict[int, dict]:
    """{unit row: text and context} for the drawn rows only; two streamed passes."""
    got = {i: u for i, u in enumerate(ec.read_jsonl(Path(units) / f'units-{dims.UNIT}.jsonl')) if i in rows}
    ids = {u['members'][0]: i for i, u in got.items()}
    context = {r['sentence_id']: r['context'] for r in ec.read_jsonl(frame) if r['sentence_id'] in ids}
    return {i: {'text': u['text'], 'context_before': context[u['members'][0]]['previous'] or '',
                'context_after': context[u['members'][0]]['next'] or ''} for i, u in got.items()}


def write(root, out) -> dict:
    inputs = inputs_of(root)
    record = check_freeze(out, inputs)
    target = Path(out) / 'results.json'
    if target.exists():
        raise SystemExit('refused: results.json is there already; one write per freeze')
    began = time.perf_counter()
    e, c = Path(root) / 'epistemic-dims', Path(root) / 'epistemic-corpus-v3'
    units, frame = c / 'units', c / 'frame.jsonl'
    r30, r32 = (json.loads(inputs[f'{r} run.json'].read_text()) for r in ('ep30', 'ep32'))
    f30 = json.loads(inputs['ep30 freeze.json'].read_text())
    tests = tests_input()

    # Groups, reference and scores as ep32 builds them (epistemic_rivals.run), from the imported functions.
    nums = dims.load_numbers(units, (dims.LEXICON,))
    keep = nums['keep']
    axes = dims.axes_of(nums, dims.LEXICON)
    marks = {d: {k: axes[d][k] for k in ('high', 'low', 'marked', 'free')} for d in dims.JUDGED}
    marks[ep.GENERAL]['free'] = ~axes[ep.GENERAL]['marked']
    past = nums['wide'][dims.LEXICON][keep, dims.DIMS.index(ep.GENERAL)]
    features = {'past auxiliary': past, 'negation': distinct.negation(units, keep)}
    doc, words = nums['doc'][keep], nums['words'][keep]
    reference = distinct.variant_inputs('frozen', {'scores': {}, 'marks': marks, 'features': features, 'doc': doc,
                                                   'words': words})['reference']
    vm, dm = f30['vector_marks'][dims.UNIT]['model_sha256'], f30['pair_vectors_model']
    sc = rv.scores(e / 'v3-vectors', dims.UNIT, rv.directions(e / 'ep17', {'length': True}, list(SHOWN)), vm, dm)
    sc = {d: s[keep] for d, s in sc.items()}
    one = es.document_draws(r32['documents'], 1, 0)
    faults = []
    if int(reference.sum()) != r32['reference']:
        faults.append(f'reference {int(reference.sum())} differs from ep32 ({r32["reference"]})')
    for d in SHOWN:
        if int(marks[d]['high'].sum()) != r32['t1'][d]['raw']['n']:
            faults.append(f'{d}: marked group {int(marks[d]["high"].sum())} differs from ep32 ({r32["t1"][d]["raw"]["n"]})')
        point = es.within_auc(sc[d], marks[d]['high'], reference, doc, one)[0]
        if abs(point - r32['t1'][d]['raw']['auc']) > SAME:
            faults.append(f'{d}: point T1 {point:.4f} differs from ep32 ({r32["t1"][d]["raw"]["auc"]})')
    if faults:
        raise SystemExit(f'refused: {"; ".join(faults)}')
    print('groups and scores are those of ep32', flush=True)

    families = {d: _high_families(d) for d in SHOWN}
    fam_all = _family_pass(units, keep, [f for d in SHOWN for f in families[d]])
    any_marker = np.logical_or.reduce([axes[d]['marked'] for d in dims.DIMS])
    shown = (nums['usable'] & nums['sentence'])[keep]
    kept_rows = np.flatnonzero(keep)
    taken, parts, drawn = set(), {}, {}
    at = 0
    for n, d in enumerate(SHOWN):
        fam = fam_all[:, at:at + len(families[d])]
        at += len(families[d])
        group = marks[d]['high']
        agree, level = agrees(sc[d], reference, doc)
        fires = {'families': [{'family': f, 'marked': int((group & fam[:, j]).sum())} for j, f in enumerate(families[d])],
                 'marked': int(group.sum()), 'kept': int(len(group)),
                 'coverage_dimension': round(float(axes[d]['marked'].mean()), 4),
                 'coverage_any': round(float(any_marker.mean()), 4)}
        removal = family_table(fam, families[d], group, agree)
        removal['no_level'] = int((group & np.isnan(level)).sum())
        rows = {'agrees': draw(group & agree & shown, fam, doc, SAMPLE['agrees'], [SEED, n, 0], taken),
                'disagrees': draw(group & ~agree & ~np.isnan(level) & shown, fam, doc, SAMPLE['disagrees'], [SEED, n, 1], taken)}
        parts[d] = {'fires': fires, 'removal': removal, 'candidates': {'agrees': int((group & agree & shown).sum()),
                    'disagrees': int((group & ~agree & ~np.isnan(level) & shown).sum())}}
        drawn[d] = [(kind, i, [families[d][j] for j in np.flatnonzero(fam[i])], float(sc[d][i]), float(level[i]))
                    for kind, got in rows.items() for i in got]
    texts = _texts(units, frame, {int(kept_rows[i]) for rows in drawn.values() for _, i, *_ in rows})

    dimensions = []
    for d in SHOWN:
        name, high, low = NAMES[d]
        fig = copy_figures(r32, d)
        res = outcome(fig['t1']['pass'], fig['t2']['pass'], tests[d]['t3']['state'])
        examples = []
        for kind, i, fams, score, lvl in drawn[d]:
            t = texts[int(kept_rows[i])]
            examples.append({'kind': kind, **t, 'families': fams, 'marker_hits': em.score(t['text'], dims.LEXICON)[d]['hits'],
                             'direction_score': round(score, 4), 'document_level': round(lvl, 4)})
        dimensions.append({'id': d, 'name': name, 'pole_high': high, 'pole_low': low, 'definition': DEFINITIONS[d],
                           'outcome': res, 'outcome_provisional': True, 'outcome_reason': outcome_reason(res, tests[d]),
                           **fig, **tests[d], 'fires_on': parts[d]['fires'], 'level_removal': parts[d]['removal'],
                           'candidates': parts[d]['candidates'], 'examples': examples})
    word_lists = [{'id': d, 'name': NAMES[d][0], 'status': 'marker score only (word list), outside the G-01 claim',
                   't1_raw': {k: r32['t1'][d]['raw'][k] for k in ('auc', 'ci', 'n')}, 't2_pass': bool(r32['t2'][d]['pass']),
                   't2_answer': r32['t2'][d]['frozen']} for d in WORD_LISTS]
    parked = [{'id': d, 'name': NAMES[d][0], 'status': 'parked for this method'} for d in PARKED]
    results = {
        'version': VERSION, 'run': RUN,
        'basis': {'built_by': 'LLM-built, no expert judgment', 'documents': r32['documents'], 'sentences': r32['rows_read'],
                  'sentences_kept': r32['kept'], 'reference': r32['reference'], 'frame_version': f30['frame_version'],
                  'lexicon': dims.LEXICON,
                  'runs': [{'run': 'ep30', 'freeze_sha256': r30['freeze_sha256']}, {'run': 'ep32', 'freeze_sha256': r32['freeze_sha256']}],
                  'page_freeze_sha256': ec.sha256(Path(out) / 'freeze.json')},
        'level': {k: LEVEL[k] for k in ('rule', 'provisional', 'confirmed_in', 'note')},
        'sample': SAMPLE, 'dimensions': dimensions, 'word_lists': word_lists, 'parked': parked,
        'caveats': CAVEATS}
    results = dims.clean(results)
    check(results)
    target.write_text(json.dumps(results, indent=1, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    facts = {'seconds': round(time.perf_counter() - began), 'peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
             'peak_vectors_held': dims.BLOCK, 'results_sha256': ec.sha256(target), 'frozen_at': record['frozen_at'],
             'candidates': {d: parts[d]['candidates'] for d in SHOWN}}
    (Path(out) / 'write.json').write_text(json.dumps(facts, indent=1), encoding='utf-8')
    return facts


CAVEATS = [
    'LLM-built, no expert judgment: the marker words, the contrast pairs behind the directions and every figure were built by '
    'language models and code. No person has labelled a sentence.',
    'Both dimensions are detectors: a sentence counts only where a marker fires and the direction agrees. Nothing is claimed '
    'about sentences without a marker.',
    'The level of "the direction agrees" is provisional; it is to be confirmed or changed in EP-06.',
    'The separation figures say that marked sentences stand apart from the reference sentences (marker-free and without '
    'a past auxiliary or a negation) on the direction, inside documents, with each listed rival matched or removed. They do not say how often a marked sentence is the pole.',
    'No figure for two- or three-sentence windows: the check required beside them failed.',
    'Obligation and hedging are shown as word lists only; stance and inferred vs observed are parked. No other figure is '
    'given for them.',
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('freeze', 'write'))
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'freeze':
        rec = freeze_inputs(args.out, inputs_of(args.root))
        print(json.dumps({k: rec[k] for k in ('inputs', 'code', 'level', 'sample', 'frozen_at')}, indent=1))
        print('freeze_sha256', ec.sha256(Path(args.out) / 'freeze.json'))
    else:
        print(json.dumps(write(args.root, args.out), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
