"""Tests T1 and T2 of the stopping rule D-029 under the fixed rival list, in one frozen run (EP-32; D-023, D-027, D-029).
LLM-built numbers.

Caller, its own command line (experiment code, no flag; nothing here is used by product code)::

    python -m experiments.epistemic_rivals freeze PATHS   (writes OUT/freeze.json; refuses if one is there)
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m experiments.epistemic_rivals run PATHS

    PATHS: --out OUT --units UNITS --vectors VECTORS --frame FRAME --ep17 EP17 --ep30 EP30

``UNITS``, ``VECTORS`` and ``FRAME`` are the version-3 sentences, their stored vectors and the frame; ``EP17`` the folder of
run ep17 (pair vectors), ``EP30`` the folder of run ep30 (freeze, run). All but ``--out`` are read only. ``freeze`` refuses
when the sentence vectors, units, frame, pair vectors, pair rows or the EP-27 rule differ from the ep30 freeze; ``run``
refuses without ``OUT/freeze.json``, when anything frozen differs, and when ``OUT/run.json`` is there already (a stopped run
is given again with the same command; never a second freeze).

No new pairs, no new directions, nothing embedded: the directions are those ep30 used (stored ep17 pair vectors, set ep21),
the scores go through the EP-24 projection step (``epistemic_run_v3.scores``). The rule is ``RULE``; ``cues`` computes the
rival cues of one sentence from its text, ``t1_table`` test T1 of one dimension, ``t2_read`` test T2 from the answers of the
EP-27 rule and its variants (``epistemic_run_v3.rule_variants``, unchanged).

Memory: unit texts are streamed (``epistemic_dims.load_numbers``, the cue pass, the negation pass of the rule); per sentence
only numbers are held; vectors are memory-mapped and projected in blocks of 8192 rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_distinct as distinct
from experiments import epistemic_ep21_variants as ev
from experiments import epistemic_pairs as ep
from experiments import epistemic_run_v3 as rv
from experiments import epistemic_stats as es

HERE = Path(__file__).resolve().parent
PATHS = ('out', 'units', 'vectors', 'frame', 'ep17', 'ep30')
RIVALS = ('document', 'length', 'past tense', 'negation', 'first person', 'quotation marks', 'determiner share', 'modal word')
BINARY = ('past tense', 'negation', 'first person', 'quotation marks', 'modal word')

PAST_STOP = ('need', 'needed', 'indeed', 'speed', 'seed', 'feed', 'bed', 'red', 'shed', 'proceed', 'exceed', 'succeed', 'embed',
             'hundred', 'breed', 'greed', 'weed', 'deed', 'creed', 'reed', 'bleed', 'freed', 'steed', 'heed')
CUE_RULES = {
    'past tense': r"\b(?:[Ww]as|[Ww]ere|[Hh]ad|[Dd]id)\b|\b[A-Za-z]{2,}ed\b",  # minus the words of PAST_STOP
    'negation': ev.NEGATION.pattern,
    'first person': dims.FIRST_PERSON.pattern,
    'quotation marks': '["“”„«»‘]',  # the right single mark (apostrophe) does not count
    'modal word': r"\b(?:[Cc]an|[Cc]ould|[Mm]ay|[Mm]ight|[Mm]ust|[Ss]hall|[Ss]hould|[Ww]ill|[Ww]ould|[Oo]ught)\b|\b(?:[Cc]an|[Ww]o)n't\b",
    'determiner share': r"\b(?:[Aa]|[Aa]n|[Tt]he|[Tt]his|[Tt]hat|[Tt]hese|[Tt]hose|[Ee]ach|[Ee]very|[Ss]ome|[Aa]ny|[Aa]ll|[Bb]oth|"
                        r"[Ee]ither|[Nn]either)\b",  # matches over whitespace-split words
}
_RE = {k: re.compile(v) for k, v in CUE_RULES.items()}
_STOP = re.compile(r'\b(?:' + '|'.join(PAST_STOP) + r')\b', re.IGNORECASE)

FLOORS = {'raw': 0.65, 'raw_lower': 0.60, 'rival': 0.60}
DETERMINER_STEP, DETERMINER_TOP = 0.05, 6  # determiner-share classes 0 to 6 of width 0.05 (the last open)
QUARTILES = (25, 75)

RULE = {
    'name': 'd029_t1_t2',
    't1': (
        'Per judged dimension D, its high marked group (lexicon 6) against the one reference of the EP-27 rule (kept sentences free '
        'of the markers and wide families of all four judged dimensions, without negation and past auxiliary), on the score of D\'s '
        'direction (ep17 pair vectors, set ep21, as ep30). Figure: AUC with pairs only inside one document (raw). Under each rival: '
        'matched (pairs only inside one document and one stratum of the rival) and removed (binary cue: sentences with the cue '
        'left out of group and reference; length and determiner share: scores after least squares on the cue and one constant '
        'per document; document: the lowest AUC with one document left out, over all documents). Length strata: word counts '
        'within a factor 1.1; determiner-share strata: classes of width 0.05, the seventh open; binary cue strata: cue or not. A '
        'form is defined when at least "least" group sentences share a stratum (document x stratum) with a reference sentence '
        '(removed: when at least "least" group sentences remain); otherwise it is reported as not tested. Pass: raw at least '
        'floors.raw, its lower interval end at least floors.raw_lower, and under every rival at least one form defined and '
        'every defined form at least floors.rival. Intervals: 2.5 and 97.5 percentiles over document resamples.'),
    'reopen': (
        'Per rival, the distance |AUC - 0.5| of the rival\'s own group against the same reference on D\'s direction, inside '
        'documents, against D\'s own distance (raw). Rival group: binary cue: sentences with the cue not marked on D; length and '
        'determiner share: the further of the two groups at or below the 25th and at or above the 75th percentile of the '
        'reference, not marked on D; document: none. Reopens when the rival group stands further than D\'s group.'),
    't2': ('The EP-27 rule as frozen (epistemic_distinct.RULE) and its published variants on the same scores. Pass: frozen '
           'reads "distinct", no variant reads "not distinct", at most one variant reads "undecided" or "too few".'),
    'cue_rules': CUE_RULES, 'past_stoplist': list(PAST_STOP), 'rivals': list(RIVALS), 'floors': FLOORS,
    'least': dims.LEAST_GROUP, 'length_step': dims.LENGTH_STEP, 'determiner_step': DETERMINER_STEP,
    'determiner_top': DETERMINER_TOP, 'quartiles': list(QUARTILES), 'judged': list(dims.JUDGED), 'pole': 'high',
    'draws': dims.DRAWS, 'seed': dims.BOOT_SEED, 'lexicon': dims.LEXICON, 'set': 'ep21',
    'not_a_threshold': 'no G-01 threshold; the readings are reported for D-029, not tuned',
}


# --- cues -------------------------------------------------------------------------------------------

def cues(text: str) -> dict:
    """The rival cues of one sentence by ``CUE_RULES``: five booleans and the determiner share (determiners per word)."""
    words = max(len(text.split()), 1)
    past = any(not _STOP.fullmatch(m.group(0)) for m in _RE['past tense'].finditer(text))
    out = {k: bool(_RE[k].search(text)) for k in BINARY if k != 'past tense'} | {'past tense': past}
    return out | {'determiner share': len(_RE['determiner share'].findall(text)) / words}


def cue_arrays(units, keep) -> dict[str, np.ndarray]:
    """Cues per kept sentence; one streamed pass, no text kept."""
    rows = [cues(u['text']) for i, u in enumerate(ec.read_jsonl(Path(units) / f'units-{dims.UNIT}.jsonl')) if keep[i]]
    return {k: np.array([r[k] for r in rows]) for k in (*BINARY, 'determiner share')}


# --- T1 ---------------------------------------------------------------------------------------------

def _shared(group, reference, doc, stratum) -> int:
    """Group sentences that share document and stratum with a reference sentence."""
    place = doc.astype(np.int64) * 10_000 + (0 if stratum is None else stratum.astype(np.int64))
    return int(np.isin(place[group], place[reference]).sum())


def _form(score, group, reference, doc, draws, least, stratum=None) -> dict:
    n = _shared(group, reference, doc, stratum)
    if n < least:
        return {'auc': None, 'ci': [None, None], 'n': n}
    value, boot = es.within_auc(score, group, reference, doc, draws, stratum)
    return {'auc': value, 'ci': list(es.interval(boot)), 'n': n}


def _leave_one_out(score, group, reference, doc, draws, least) -> dict:
    """The lowest AUC inside documents with one document left out, over every document that holds group sentences."""
    each = []
    for i in np.unique(doc[group]):
        left = doc != i
        if (group & left).sum() >= least:
            each.append(es.within_auc(score, group & left, reference & left, doc, draws[:1])[0])
    each = [e for e in each if np.isfinite(e)]
    return {'auc': float(min(each)) if each else None, 'ci': [None, None], 'n': int(group.sum()), 'documents_left_out': len(each)}


def _distance(score, group, reference, doc, draws, least):
    if group.sum() < least:
        return None, int(group.sum())
    value, _ = es.within_auc(score, group, reference, doc, draws[:1])
    return (abs(value - .5) if np.isfinite(value) else None), int(group.sum())


def _quartile_groups(x, reference, free):
    low, high = np.percentile(x[reference], QUARTILES)
    return {'low': free & (x <= low), 'high': free & (x >= high)}


def t1_table(score, group, reference, marked, doc, words, cue, draws, least: int = dims.LEAST_GROUP) -> dict:
    """Test T1 of one dimension, as in ``RULE['t1']``, with the reopen read of ``RULE['reopen']`` per rival.

    ``group``: the marked group; ``reference``: the one reference; ``marked``: sentences marked on the dimension;
    ``cue``: {binary rival: bool per sentence, 'determiner share': float per sentence}."""
    value, boot = es.within_auc(score, group, reference, doc, draws)
    raw = {'auc': value, 'ci': list(es.interval(boot)), 'n': int(group.sum()), 'n_reference': int(reference.sum())}
    own = abs(value - .5)
    free = ~marked
    rivals = {}
    for name in RIVALS:
        if name == 'document':
            r = {'matched': raw | {'note': 'every figure is inside documents'},
                 'removed': _leave_one_out(score, group, reference, doc, draws, least), 'rival_distance': None, 'rival_n': None}
        elif name in ('length', 'determiner share'):
            x = np.log(np.maximum(words, 1)) if name == 'length' else cue['determiner share']
            stratum = dims.length_class(words) if name == 'length' else \
                np.minimum(np.floor(cue['determiner share'] / DETERMINER_STEP), DETERMINER_TOP).astype(int)
            left = es.residual(score, np.asarray(x, float)[:, None], doc)
            dist = [_distance(score, g, reference, doc, draws, least)
                    for g in _quartile_groups(np.asarray(words if name == 'length' else x, float), reference, free).values()]
            dist = [d for d in dist if d[0] is not None]
            far = max(dist, key=lambda d: d[0]) if dist else (None, 0)
            r = {'matched': _form(score, group, reference, doc, draws, least, stratum),
                 'removed': _form(left, group, reference, doc, draws, least),
                 'rival_distance': far[0], 'rival_n': far[1]}
        else:
            c = np.asarray(cue[name], bool)
            d, n = _distance(score, c & free, reference, doc, draws, least)
            r = {'matched': _form(score, group, reference, doc, draws, least, c.astype(int)),
                 'removed': _form(score, group & ~c, reference & ~c, doc, draws, least),
                 'rival_distance': d, 'rival_n': n}
        r['reopens'] = r['rival_distance'] is not None and r['rival_distance'] > own
        forms = [f['auc'] for f in (r['matched'], r['removed']) if f['auc'] is not None]
        r['pass'] = bool(forms) and min(forms) >= FLOORS['rival']
        rivals[name] = r
    failed = ([] if value >= FLOORS['raw'] and raw['ci'][0] >= FLOORS['raw_lower'] else ['raw']) + \
        [n for n, r in rivals.items() if not r['pass']]
    return {'raw': raw, 'own_distance': own, 'rivals': rivals, 'failed': failed, 'pass': not failed,
            'reopened_by': [n for n, r in rivals.items() if r['reopens']]}


# --- T2 ---------------------------------------------------------------------------------------------

def t2_read(answers: dict[str, str]) -> dict:
    """Test T2 from {variant: answer} of the EP-27 rule, as in ``RULE['t2']``."""
    others = {v: a for v, a in answers.items() if v != 'frozen'}
    weak = [v for v, a in others.items() if a in ('undecided', 'too few')]
    against = [v for v, a in others.items() if a == 'not distinct']
    ok = answers.get('frozen') == 'distinct' and not against and len(weak) <= 1
    return {'pass': ok, 'frozen': answers.get('frozen'), 'not_distinct': against, 'undecided_or_too_few': weak}


# --- freeze -----------------------------------------------------------------------------------------

def code_files() -> dict[str, str]:
    return rv.code_files() | {str(Path(__file__).resolve().relative_to(HERE.parent)): ec.sha256(Path(__file__).resolve())}


def _pairs_key() -> dict[str, str]:
    return {'ep21': rv._rows_key(length=True), 'all_writers': rv._rows_key(length=True, writers='all')}


def _state(paths) -> dict:
    units, vectors, ep17, ep30 = (Path(paths[k]) for k in ('units', 'vectors', 'ep17', 'ep30'))
    return {'rule': RULE, 'floors': FLOORS, 'seeds': {'draws': RULE['draws'], 'seed': RULE['seed']}, 'code': code_files(),
            'distinct_rule': distinct.RULE,
            'inputs': {'units.json': ec.sha256(units / 'units.json'),
                       'units-sentence.jsonl': ec.sha256(units / 'units-sentence.jsonl'),
                       'vectors-sentence.npy': ec.sha256(vectors / 'vectors-sentence.npy'),
                       'vectors-sentence.json': ec.sha256(vectors / 'vectors-sentence.json'),
                       'frame.jsonl': ec.sha256(paths['frame']),
                       **{f'ep17 {n}': ec.sha256(ep17 / n) for n in ('pair-vectors.npy', 'pair-vectors.json')},
                       'ep30 freeze.json': ec.sha256(ep30 / 'freeze.json'), 'ep30 run.json': ec.sha256(ep30 / 'run.json')},
            'pairs': _pairs_key()}


def _faults(state, paths) -> list[str]:
    old, i, out = json.loads((Path(paths['ep30']) / 'freeze.json').read_text()), state['inputs'], []
    for what, a, b in (('sentence vectors', i['vectors-sentence.npy'], old['vectors']['sentence']),
                       ('sentence units', i['units-sentence.jsonl'], old['unit_files']['sentence']),
                       ('frame', i['frame.jsonl'], old['frame_sha256']),
                       ('pair vectors', [i['ep17 pair-vectors.npy'], i['ep17 pair-vectors.json']],
                        [old['pair_vectors'].get('pair-vectors.npy'), old['pair_vectors'].get('pair-vectors.json')]),
                       ('pair rows', state['pairs'], old['pairs']),
                       ('EP-27 rule', json.loads(json.dumps(state['distinct_rule'])), old['rule'])):
        if a != b:
            out.append(f'the {what} differ from the ep30 freeze')
    return out


def freeze(paths) -> dict:
    target = Path(paths['out']) / 'freeze.json'
    if target.exists():
        raise SystemExit('refused: freeze.json is there already; one freeze per run')
    state = _state(paths)
    if found := _faults(state, paths):
        raise SystemExit(f'refused: {"; ".join(found)}')
    record = json.loads(json.dumps(state)) | {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(paths) -> dict:
    target = Path(paths['out']) / 'freeze.json'
    if not target.exists():
        raise SystemExit('refused: no freeze.json; run freeze first')
    record, state = json.loads(target.read_text(encoding='utf-8')), json.loads(json.dumps(_state(paths)))
    wrong = [f'{k} differs from freeze.json' for k, v in state.items() if record.get(k) != v] + _faults(state, paths)
    if wrong:
        raise SystemExit(f'refused: {"; ".join(wrong)}')
    return record


# --- the run ----------------------------------------------------------------------------------------

def run(paths) -> dict:
    target = Path(paths['out']) / 'run.json'
    if target.exists():
        raise SystemExit('refused: run.json is there already; one run per freeze')
    record = check_freeze(paths)
    began = time.perf_counter()
    ep30 = json.loads((Path(paths['ep30']) / 'freeze.json').read_text())
    units = paths['units']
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
    cue = cue_arrays(units, keep)
    documents = ep30['units']['documents']
    draws = es.document_draws(documents, RULE['draws'], RULE['seed'])
    vm, dm = ep30['vector_marks'][dims.UNIT]['model_sha256'], ep30['pair_vectors_model']
    sc = rv.scores(paths['vectors'], dims.UNIT, rv.directions(paths['ep17'], {'length': True}, dims.JUDGED), vm, dm)
    sc_all = rv.scores(paths['vectors'], dims.UNIT, rv.directions(paths['ep17'], {'length': True, 'writers': 'all'}, dims.JUDGED),
                       vm, dm)
    sc, sc_all = {d: s[keep] for d, s in sc.items()}, {d: s[keep] for d, s in sc_all.items()}
    out = {'freeze_sha256': ec.sha256(Path(paths['out']) / 'freeze.json'), 'frozen_at': record['frozen_at'],
           'rows_read': len(keep), 'kept': int(keep.sum()), 'documents': documents, 'reference': int(reference.sum()),
           'cue_counts': {k: int(np.asarray(v, bool).sum()) for k, v in cue.items() if k in BINARY},
           'determiner_share_median': float(np.median(cue['determiner share'])), 't1': {}}
    for d in dims.JUDGED:
        out['t1'][d] = t1_table(sc[d], marks[d]['high'], reference, marks[d]['marked'], doc, words, cue, draws)
        print('t1', d, out['t1'][d]['pass'], out['t1'][d]['failed'], flush=True)
    out['rule'] = rv.rule_variants(units, nums, axes, keep, sc, sc_all, documents)
    out['t2'] = {d: t2_read({v: t[d]['answer'] for v, t in out['rule']['variants'].items()}) for d in dims.JUDGED}
    out['verdict'] = {d: {'t1': out['t1'][d]['pass'], 't2': out['t2'][d]['pass']} for d in dims.JUDGED}
    out = dims.clean(out)
    out['seconds'] = round(time.perf_counter() - began)
    out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    out['peak_vectors_held'] = dims.BLOCK
    target.write_text(json.dumps(out, indent=1, allow_nan=False), encoding='utf-8')
    return out


def _f(x) -> str:
    return '-' if x is None else f'{x:.3f}'


def _ci(form) -> str:
    lo, hi = form.get('ci') or (None, None)
    return '' if lo is None else f' ({lo:.3f} to {hi:.3f})'


def table(out) -> str:
    """T1 per dimension and rival as Markdown, then T2 and the verdict."""
    lines = ['| Dimension | Rival | Matched AUC (interval) n | Removed AUC (interval) n | Rival group distance (n) | Own distance | Reopens | Pass |',
             '|---|---|---|---|---|---|---|---|']
    for d, t in out['t1'].items():
        r = t['raw']
        lines.append(f"| {d} | raw | {_f(r['auc'])}{_ci(r)} n {r['n']} | | | "
                     f"{_f(t['own_distance'])} | | {'pass' if 'raw' not in t['failed'] else 'fail'} |")
        for name, x in t['rivals'].items():
            m, v = x['matched'], x['removed']
            lines.append(f"| {d} | {name} | {_f(m['auc'])}{_ci(m)} n {m['n']} | "
                         f"{_f(v['auc'])}{_ci(v)} n {v['n']} | {_f(x['rival_distance'])} (n {x['rival_n']}) | "
                         f"{_f(t['own_distance'])} | {'yes' if x['reopens'] else 'no'} | {'pass' if x['pass'] else 'fail'} |")
    lines += ['', '| Dimension | T2 frozen | not distinct in | undecided or too few in | T1 | T2 |', '|---|---|---|---|---|---|']
    for d, t in out['t2'].items():
        lines.append(f"| {d} | {t['frozen']} | {', '.join(t['not_distinct']) or '-'} | {', '.join(t['undecided_or_too_few']) or '-'} | "
                     f"{'pass' if out['verdict'][d]['t1'] else 'fail'} | {'pass' if t['pass'] else 'fail'} |")
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('freeze', 'run'))
    for name in PATHS:
        ap.add_argument(f'--{name}', type=Path, required=True)
    args = ap.parse_args(argv)
    paths = {n: getattr(args, n) for n in PATHS}
    if args.cmd == 'freeze':
        rec = freeze(paths)
        print(json.dumps({k: rec[k] for k in ('floors', 'seeds', 'code', 'inputs', 'frozen_at')}, indent=1))
    else:
        print(table(run(paths)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
