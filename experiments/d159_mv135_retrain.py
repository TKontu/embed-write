"""MV-135 (D-159, D-161, D-162): MV-84's recipe fitted again on MV-134's labels, and read beside MV-84.

Caller: its own command line, unwired by design (the freeze of the production checkpoint reads the result)::

    python -m experiments.d159_mv135_retrain freeze | verify-freeze [--allow-step2]        (step 1, nothing is fitted)
    python -m experiments.d159_mv135_retrain ready                                         (step 2, first)
    python -m experiments.d159_mv135_retrain fit --fold N                                  (step 2, one lease for each fold)
    python -m experiments.d159_mv135_retrain score | evaluate                              (step 2)

Written before the labels exist. ``fit`` takes the digests of MV-134's two tables from that row's results record on
``origin/main``, and one line of ``docs/decisions.md`` there says how MV-136 ended. The plan, the trainer, the scorer, the
bootstrap and the guards are those of MV-84, OOD-01, MV-122 and MV-126, imported and not changed.

N is the new model, O is MV-84's stored predictions; both are read against the new labels. LLM-built and provisional: no
person judged a sentence, no gate is passed. ``test_half`` is refused by document id before any text is opened.

Memory: one model and one section (at most 2,048 tokens) at a time; the text of 24 private and 40 public documents and the
class probabilities of about 10,600 sentences are held in memory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import NamedTuple

import numpy as np

from experiments import d116_public_ood_eval as d116
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d119_mv126_topup_effect as t126
from experiments import d159_relabel as rl
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import preregistration

ROW, GATE = 'MV-135', 'd159_mv135_retrain'
REPO = mtm.REPO

KEPT, OWN, LIMITS = t126.PASSING_MARKS, rl.MARK, 'states_a_limitation'
HEADS = {'dropped': ('role', *KEPT, OWN), 'added': ('role', *KEPT, OWN, LIMITS)}  # by how MV-136 ended
ROLE_CLASSES, FOLDS, SEEDS = t126.ROLE_CLASSES, t126.FOLDS, t126.SEEDS
PARTS = {'private': 'discovery', 'public': 'public'}  # a population of the readings -> its part in the label files

DRAWS, SEED, MARGIN = 2000, 135001, 0.02
USABLE, USABLE_LOW = 0.60, 0.50

# The labels that do not exist yet: where their digests stand on origin/main, and the names of the files.
TABLE_RECORD = 'discovery/mv134-relabel-results-r313.md'
LABEL_RECORD = 'discovery/mv136-limitation-mark-labels-r313.md'
TABLES = {part: f'table-{part}.jsonl' for part in ('discovery', 'public')}
LABEL_FILES = {part: f'label-{part}.jsonl' for part in ('discovery', 'public')}
MARK_LINES = {'added': f'Mark-Added: {LIMITS}', 'dropped': f'Mark-Dropped: {LIMITS}'}

EXPECTED_SHA256 = {
    **{group: dict(files) for group, files in t126.EXPECTED_SHA256.items() if group != 'ood05'},
    'mv134_record': {'d159_relabel.json': '7eb5d402ecfe87c5762384932754fa9ca30c2d261e7016cb9d9675901b5a60b5'},
}


class At(NamedTuple):
    """Every place this row reads or writes."""
    out: Path
    record: Path
    data: t126.Inputs   # MV-84, OOD-01, the two lists of documents, the encoder (its top-up folder is not used)
    mv134: Path         # the folder of MV-134's two tables
    mv134_record: Path  # the record of MV-134's freeze
    mv136: Path         # the folder of MV-136's two label files
    docs: Path          # read as it stands on origin/main


PRODUCTION = At(out=mv122.MOVES / 'mv135-r313', record=preregistration.DEFAULT_ROOT / f'{GATE}.json',
                data=t126.Inputs(expected_sha256=EXPECTED_SHA256), mv134=mv122.MOVES / 'mv134-r313',
                mv134_record=preregistration.DEFAULT_ROOT / 'd159_relabel.json', mv136=mv122.MOVES / 'mv136-r313',
                docs=REPO / 'docs')


def _refuse(text: str) -> SystemExit:
    return SystemExit(f'refused: {text}')


# --- the labels that did not exist when this was written ----------------------------------------------------------

def pinned(text: str, names, may_miss=()) -> dict:
    """The digest of each file: one whole line ``<64 hex digits><two spaces><name>``, as ``sha256sum`` writes it. A name of
    ``may_miss`` may stand behind ``not-measured`` instead, which gives None."""
    out = {}
    for name in names:
        word = '[0-9a-f]{64}' + ('|not-measured' if name in may_miss else '')
        found = {m[1] for m in (re.fullmatch(rf'({word})  {re.escape(name)}', x) for x in text.split('\n')) if m}
        if len(found) != 1:
            raise _refuse(f'the record holds {len(found)} different digests of {name}; one line "<sha256>  {name}" is needed')
        out[name] = None if found == {'not-measured'} else found.pop()
    return out


def mark_end(text: str) -> str:
    """How MV-136 ended: the decisions hold exactly one of the two lines, once and alone on its line."""
    near = [x for x in text.split('\n') if x.strip() in MARK_LINES.values()]
    if len(near) != 1 or near[0] not in MARK_LINES.values():
        raise _refuse('docs/decisions.md on origin/main does not say how MV-136 ended: exactly one of the lines '
                      f'`{MARK_LINES["added"]}` and `{MARK_LINES["dropped"]}` must stand there, once and alone on its line')
    return next(end for end, line in MARK_LINES.items() if line == near[0])


def _on_main(at: At, name: str) -> str:
    data = rl._main_bytes(at.docs / name)
    if data is None:
        raise _refuse(f'docs/{name} does not stand on origin/main (fetch first, if it was just merged)')
    return data.decode('utf-8')


def _own_record(at: At) -> None:
    if rl._main_bytes(at.record) != Path(at.record).read_bytes():
        raise _refuse('the own record of this freeze does not stand on origin/main as it stands here (fetch first, if it was '
                      'just merged)')


def _rows(folder: Path, digests: dict) -> dict:
    """The rows of each file, after its digest; None for a file that is not measured."""
    out = {}
    for name, digest in digests.items():
        path = Path(folder) / name
        if digest is None:
            out[name] = None
            continue
        if not path.is_file() or mtm._sha256_file(path) != digest:
            raise _refuse(f'{name} is missing or is not the file whose sha256 stands on origin/main')
        out[name] = d116._read_jsonl(path, name)
    return out


def _tables(at: At) -> tuple:
    digests = pinned(_on_main(at, TABLE_RECORD), TABLES.values())
    return digests, _rows(at.mv134, digests)


def _follows_the_rule(kind: str, c) -> bool:
    """MV-84's label rule: the same answer gives the label, two answers a target split 0.5/0.5, unsure or missing none."""
    if not isinstance(c, dict) or set(c) != {'A', 'B', 'soft'}:
        return False
    answers = (*ROLE_CLASSES, None) if kind == 'role' else mtm.MARK_ANSWERS
    return c['A'] in answers and c['B'] in answers and rl.label_cell(kind, c['A'], c['B']) == c


def _key(r: dict) -> tuple:
    return r['doc'], r['section'], r['sentence']


def _stored(at: At) -> dict:
    """MV-84's table and OOD-01's, with the key of this row's label files."""
    return {'discovery': d116._read_jsonl(Path(at.data.mv84_dir) / 'table_compat.jsonl', 'mv84/table_compat.jsonl'),
            'public': [{**r, 'sentence': r['index']} for r in d116._read_jsonl(
                Path(at.data.ood_dir) / 'table_compat.jsonl', 'ood01/table_compat.jsonl')]}


def _check_table(part: str, rows: list, stored: list) -> list:
    """Refuse unless the table is the stored one with other roles and the new mark. Returns the labels it has no column of."""
    name = TABLES[part]
    if [_key(r) for r in rows] != [_key(r) for r in stored]:
        raise _refuse(f'{name} does not hold the stored sentences in their order')
    never = dict(use='main', counts=False, top_up=[], fold=None, training='never')
    for r, s in zip(rows, stored):
        if part == 'public':
            if any(k not in r or r[k] != x for k, x in never.items()):
                raise _refuse(f'a row of {name} is not marked as never for training')
        elif {k: x for k, x in r.items() if k not in ('role', 'marks')} != {
                k: x for k, x in s.items() if k not in ('role', 'marks')}:
            raise _refuse(f'a row of {name} differs from MV-84 in more than its labels')
        if set(r['marks']) - {OWN} != set(KEPT):
            raise _refuse(f'a row of {name} does not hold the seven kept marks and {OWN} only')
        if any(r['marks'][m] != rl.label_cell('mark', s['marks'][m]['A'], s['marks'][m]['B']) for m in KEPT):
            raise _refuse(f'a kept mark of {name} differs from the stored one')
    missing = []
    for label, cells in (('role', [r.get('role') for r in rows]), (OWN, [r['marks'].get(OWN) for r in rows])):
        have = sum(c is not None for c in cells)
        if have not in (0, len(rows)):
            raise _refuse(f'{name} holds {label} on some rows only')
        if not have:
            missing.append(label)
        elif not all(_follows_the_rule('role' if label == 'role' else 'mark', c) for c in cells):
            raise _refuse(f'{label} of {name} does not follow the label rule')
    return missing


def _join(rows: list, labels: list, name: str) -> list:
    """The added mark, joined by document, section and sentence; both sides must hold the same sentences."""
    cells = {_key(r): r['marks'].get(LIMITS) for r in labels}
    if len(cells) != len(labels) or set(cells) != {_key(r) for r in rows}:
        raise _refuse(f'{name} does not hold the sentences of the table, each once')
    if not all(_follows_the_rule('mark', c) for c in cells.values()):
        raise _refuse(f'{LIMITS} of {name} does not follow the label rule')
    return [{**r, 'marks': {**r['marks'], LIMITS: cells[_key(r)]}} for r in rows]


class Labels(NamedTuple):
    marks: tuple      # the marks that have a head, in the order of the heads
    discovery: list   # MV-84's 6,037 rows with the new labels
    public: list      # OOD-01's 3,360 rows with the new labels; they never train
    stored: dict      # both tables as they were
    about: dict       # digests, heads, and what is not measured


def load_labels(at: At, locked: set) -> Labels:
    """Both label tables, checked against origin/main and against the stored tables. ``locked``: documents that may stand in
    neither (``test_half`` and MV-33)."""
    end = mark_end(_on_main(at, 'decisions.md'))
    digests, its = _tables(at)
    tables, stored = {part: its[name] for part, name in TABLES.items()}, _stored(at)
    if {r['doc'] for rows in tables.values() for r in rows} & set(locked):
        raise _refuse('a locked document stands in a label table')
    not_measured = [f'{part}/{label}' for part, rows in tables.items() for label in _check_table(part, rows, stored[part])]
    if any(x.endswith('/role') for x in not_measured):
        raise _refuse(f'the role is not measured ({not_measured}); without it there is no fit')
    marks = [*KEPT, *([] if f'discovery/{OWN}' in not_measured else [OWN])]
    if end == 'added':
        more = pinned(_on_main(at, LABEL_RECORD), LABEL_FILES.values(), may_miss=(LABEL_FILES['public'],))
        files = _rows(at.mv136, more)
        for part, name in LABEL_FILES.items():
            if files[name] is None:
                not_measured.append(f'{part}/{LIMITS}')
            else:
                tables[part] = _join(tables[part], files[name], name)
        digests, marks = {**digests, **more}, [*marks, LIMITS]
    return Labels(tuple(marks), tables['discovery'], tables['public'], stored, {
        'mark_end': end, 'heads': ['role', *marks], 'not_measured': not_measured, 'sha256': digests})


def ready(at: At = PRODUCTION) -> dict:
    """The conditions of step 2, each True or the reason why not."""
    checks = {'own_record': lambda: _own_record(at), 'tables': lambda: _tables(at),
              'mark_ended': lambda: mark_end(_on_main(at, 'decisions.md')),
              'labels': lambda: load_labels(at, _locked(at)[0])}
    out = {}
    for name, check in checks.items():
        try:
            check()
            out[name] = True
        except SystemExit as e:
            out[name] = str(e)
    return out


# --- the recipe ---------------------------------------------------------------------------------------------------

def recipe(old: dict, marks) -> dict:
    """MV-84's config with other mark heads. Role and marks weigh 1:1 and every mark the same; no positive weight is left,
    because ``boosted``, the only mark that had one, has no head; the one stall rule and bar of all old heads hold for all new."""
    heads, new = ['role', *marks], copy.deepcopy(old)
    new['heads'] = {'active': heads, 'skip_marks': [], 'loss_weights': {'role': 1.0, **{m: 1.0 / len(marks) for m in marks}},
                    'mark_pos_weights': {}}
    for name, held, into in (('stall', old['stall'], new), ('bars', old['evaluation']['bars'], new['evaluation']),
                             ('margins', old['evaluation']['margins'], new['evaluation'])):
        if any(x != held['role'] for x in held.values()):
            raise _refuse(f"MV-84's {name} differ between heads, so a new head has no rule to take over")
        into[name] = {h: copy.deepcopy(held['role']) for h in heads}
    return new


def training_rows(labels: Labels) -> list:
    """The private rows with the labels that have a head. The guard in front of the trainer: no public row gets past it."""
    public = {r['doc'] for r in labels.public}
    for r in labels.discovery:
        if r.get('training') == 'never' or r['doc'] in public or r['use'] != 'main' or r['counts'] is not True or r['top_up']:
            raise _refuse('a public row, or one that does not count, stands among the training rows')
    return [{**r, 'marks': {m: r['marks'][m] for m in labels.marks}} for r in labels.discovery]


def _write_inputs(at: At, folder: Path, labels: Labels) -> dict:
    """The four files of the trainer. The sections are MV-84's, byte for byte."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    mv84 = Path(at.data.mv84_dir)
    files = {k: folder / n for k, n in dict(table='table.jsonl', sections='sections.jsonl', report='report.json',
                                            config='config.json').items()}
    files['table'].write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n'
                                      for r in training_rows(labels)), encoding='utf-8')
    files['sections'].write_bytes((mv84 / 'sections_compat.jsonl').read_bytes())
    mtm._atomic_json(files['report'], {'roles': list(ROLE_CLASSES), 'marks': list(labels.marks)})
    mtm._atomic_json(files['config'], recipe(mtm._load_json(mv84 / 'config.json', 'mv84/config.json'), labels.marks))
    return files


def check_plan(plan: mtm.Plan, base: mtm.Plan, labels: Labels) -> None:
    """Refuse unless the plan is MV-84's in text, units, folds and evaluated sentences, with the recipe's config and with
    exactly the targets of the label table."""
    if plan.config != recipe(base.config, labels.marks):
        raise _refuse('the training config is not the frozen recipe')
    if [(u['ids'], u['marks'], u['doc'], u['fold'], u['span']) for u in plan.units] != [
            (u['ids'], u['marks'], u['doc'], u['fold'], u['span']) for u in base.units]:
        raise _refuse('the units differ from MV-84 in text, document or fold')
    if plan.eval_mask != base.eval_mask:
        raise _refuse('the evaluated sentences differ from MV-84')
    place = _places(base)
    for h in plan.active_heads:
        classes = list(plan.head_classes[h])
        want = np.zeros((len(base.doc_of_sent), len(classes)))
        for r in labels.discovery:
            soft = (r['role'] if h == 'role' else r['marks'][h])['soft']
            if soft is not None:
                want[place[_key(r)]] = [soft.get(c, 0.0) for c in classes] if h == 'role' else [1.0 - soft, soft]
        if not np.array_equal(np.concatenate([u['targets']['shared'][h] for u in plan.units]), want):
            raise _refuse(f'the training targets of {h} are not those of the label table')


def _places(plan: mtm.Plan) -> dict:
    """(document, section, sentence) -> the place of the sentence in the plan's order."""
    return {(s['doc'], s['section'], i): s['start'] + i for s in plan.sections for i in range(s['sentences'])}


# --- step 2: fit and score ----------------------------------------------------------------------------------------

def _locked(at: At) -> tuple:
    """Document ids only: refuses if a discovery document is among the 29 of ``test_half`` or those of MV-33."""
    got = mv122.load_isolation(at.data.mv122())
    return got['blocked'] - got['docs'], got['counts']


def _start(at: At) -> tuple:
    """Everything that must hold before a fit, a score or a reading, in this order: the pins, the document ids, the records."""
    verify_freeze(at, allow_step2=True)
    locked, counts = _locked(at)
    _own_record(at)
    return load_labels(at, locked), counts


def _scorer(at: At, base: mtm.Plan, engine_factory, device) -> tuple:
    """OOD-01's sentences as units, and the proof that this scorer reads a stored MV-84 model as OOD-01 did."""
    units, index, keys = t126.public_units(at.data.ood_dir, base.config, t126._tokenizer(base.config))
    engine = engine_factory(base, device=device)
    parity = t126._parity(at.data, engine, units, index)
    mtm._release_memory(engine)
    return units, index, keys, parity


def fit(fold: int, at: At = PRODUCTION, *, engine_factory=mtm.TorchEngine, device=None) -> dict:
    """Train one fold into its own folder. A finished fold is refused; a crashed one goes on after its last seed."""
    if not mv122._int(fold) or fold not in FOLDS:
        raise _refuse(f'fold must be one of {list(FOLDS)}')
    folder = Path(at.out) / f'fold-{fold}'
    if (folder / 'fold_summary.json').exists():
        raise _refuse(f'fold {fold} is finished')
    labels, isolation = _start(at)
    base = t126.baseline_plan(at.data)
    parity = _scorer(at, base, engine_factory, device)[-1]  # before the first hour of training, not after the last
    files = _write_inputs(at, folder / 'inputs', labels)  # the same bytes on a second run, or _planned refuses
    if not (folder / 'plan.json').exists():
        mtm.plan(files, folder)
    plan, digest = mtm._planned(folder)
    check_plan(plan, base, labels)
    began = time.time()
    mtm.fit(folder, folds=[fold], engine=engine_factory(plan, device=device))
    metas, kept = t126._selected(plan, folder, digest, fold)
    summary = {
        'row': ROW, 'fold': fold, 'freeze_sha256': mtm._sha256_file(Path(at.out) / 'freeze.json'), 'plan_sha256': digest,
        'labels': labels.about, 'heads': list(plan.active_heads), 'isolation': isolation, 'parity': parity,
        'targets': {h: dict(Counter(rl.state(r['role'] if h == 'role' else r['marks'][h]) for r in labels.discovery))
                    for h in plan.active_heads},
        'training_units': sum(u['fold'] != fold for u in plan.units), 'updates_per_fit': metas[0]['updates'],
        'seeds_trained': [m['seed'] for m in metas],
        'selected_seeds': {h: [r['seed'] for r in recs] for h, recs in kept.items()},
        'models': [{k: m[k] for k in ('seed', 'finite', 'updates', 'agreement', 'peak_vram_mb', 'precision', 'card',
                                      'lease', 'seconds', 'weights_sha256')} for m in metas],
        'seconds': round(time.time() - began, 1), 'cloud_spend_usd': 0.0,
    }
    mtm._atomic_json(folder / 'fold_summary.json', summary)
    return summary


def score(at: At = PRODUCTION, *, engine_factory=mtm.TorchEngine, device=None) -> dict:
    """Held-out private and public predictions of the new models, one model in memory at a time."""
    out, folder = Path(at.out), Path(at.out) / 'score'
    if (folder / 'score.json').exists():
        raise _refuse('score/score.json exists')
    for k in FOLDS:
        if not (out / f'fold-{k}' / 'fold_summary.json').is_file():
            raise _refuse(f'fold-{k} is not finished')
    labels, _ = _start(at)
    summaries = [mtm._load_json(out / f'fold-{k}' / 'fold_summary.json', 'fold_summary.json') for k in FOLDS]
    if any(s['labels'] != labels.about for s in summaries):
        raise _refuse('a fold was trained on other labels than origin/main names now')
    base = t126.baseline_plan(at.data)
    units, index, keys, parity = _scorer(at, base, engine_factory, device)
    began, n_private = time.time(), len(base.doc_of_sent)
    arrays, used, engine = {}, {}, None
    for k in FOLDS:
        fold_dir = out / f'fold-{k}'
        plan, digest = mtm._planned(fold_dir)
        if digest != summaries[k]['plan_sha256']:
            raise _refuse(f'fold-{k} was summarised under another plan')
        check_plan(plan, base, labels)
        if engine is None:
            engine = engine_factory(plan, device=device)
            for h in plan.active_heads:
                c = len(plan.head_classes[h])
                arrays[f'private__{h}'] = np.full((len(SEEDS), n_private, c), np.nan)
                arrays[f'public__{h}'] = np.full((len(FOLDS), len(SEEDS), len(index), c), np.nan)
        _, kept = t126._selected(plan, fold_dir, digest, k)
        held_out = [u for u in plan.units if u['fold'] == k]
        for stem in sorted({r['stem'] for recs in kept.values() for r in recs}):
            net = engine.load(fold_dir / f'fold-{k}' / f'{stem}.safetensors')
            private, public = engine.probabilities(net, held_out), engine.probabilities(net, units)
            for h, recs in kept.items():
                for place, rec in enumerate(recs):
                    if rec['stem'] == stem:
                        for u, p in zip(held_out, private[h], strict=True):
                            arrays[f'private__{h}'][place, slice(*u['span'])] = p
                        arrays[f'public__{h}'][k, place] = np.concatenate(public[h])[index]
                        used[f'fold-{k}/{stem}'] = rec['weights_sha256']
            del net
            mtm._release_memory(engine)
    bad = sorted(name for name, a in arrays.items() if not np.isfinite(a).all())
    if bad:
        raise _refuse(f'missing or non-finite predictions for {bad}')
    folder.mkdir(mode=0o700, exist_ok=True)
    part = folder / 'predictions.part.npz'
    np.savez_compressed(part, **arrays)
    os.replace(part, folder / 'predictions.npz')
    meta = {
        'row': ROW, 'freeze_sha256': mtm._sha256_file(out / 'freeze.json'), 'labels': labels.about, 'parity': parity,
        'models': len(used), 'weights_sha256': used, 'private_sentences': n_private, 'public_sentences': len(index),
        'public_keys_sha256': mtm._sha256_obj([list(k) for k in keys]),
        'predictions_sha256': mtm._sha256_file(folder / 'predictions.npz'), 'precision': engine.precision,
        'card': engine.card, 'lease': mts._gq_lease(), 'seconds': round(time.time() - began, 1), 'cloud_spend_usd': 0.0,
    }
    mtm._atomic_json(folder / 'score.json', meta)
    return meta


# --- the readings: pure functions ---------------------------------------------------------------------------------

def _ends(x, what: str) -> tuple:
    if not isinstance(x, (list, tuple)) or len(x) != 2 or not all(map(mv122._num, x)) or x[0] > x[1]:
        raise _refuse(f'no reading, the interval of {what} is not two finite ordered numbers')
    return tuple(x)


def role_reading(private, public) -> str:
    """From the intervals of N minus O on (a) and on (b). "Worse" is read first: the two conditions can meet on (b)."""
    (a_lo, a_hi), (b_lo, b_hi) = _ends(private, 'role on (a)'), _ends(public, 'role on (b)')
    if a_hi < 0 or b_hi < 0:
        return 'worse'
    if a_lo > 0 and b_lo > -MARGIN:
        return 'better'
    return 'no clear difference'


def marks_reading(intervals: dict) -> str:
    """From the 14 intervals of N minus O: the seven kept marks on (a) and on (b)."""
    if set(intervals) != set(PARTS) or any(set(its) != set(KEPT) for its in intervals.values()):
        raise _refuse('no reading, the kept marks are not the seven on both populations')
    its = [_ends(x, f'{m} on {part}') for part, table in intervals.items() for m, x in table.items()]
    if any(hi < -MARGIN for _, hi in its):
        return 'harmed'
    return 'safe' if all(lo > -MARGIN for lo, _ in its) else 'uncertain'


def head_reading(kappa, interval) -> str:
    """One new head on (a), against the agreed labels."""
    low, _ = _ends(interval, 'a new head')
    if not mv122._num(kappa):
        raise _refuse('no reading, the kappa of a new head is not a finite number')
    return 'usable' if kappa >= USABLE and low >= USABLE_LOW else 'weak'


def leads_to(role: str, marks: str) -> str:
    if role not in ('worse', 'better', 'no clear difference') or marks not in ('harmed', 'safe', 'uncertain'):
        raise _refuse('a reading is missing')
    return 'planner_decides' if role == 'worse' or marks == 'harmed' else 'production_checkpoint'


# --- the figures --------------------------------------------------------------------------------------------------

def _interval(docs: list, metric) -> list:
    ci = d116._cluster_bootstrap_ci(docs, metric, draws=DRAWS, seed=SEED)
    if ci['n_valid_draws'] != DRAWS:
        raise _refuse(f'only {ci["n_valid_draws"]} of {DRAWS} bootstrap draws are finite')
    return [ci['lo'], ci['hi']]


def reading(docs: list, truth: np.ndarray, new: np.ndarray, classes: int, old: np.ndarray | None = None) -> dict:
    """Kappa of N, and with ``old`` of O and of N minus O, on the same sentences and the same document draws. Where the labels
    show fewer than two classes there is no kappa and every figure is None."""
    sides = {'new': new, **({} if old is None else {'old': old})}
    out = {'sentences': len(truth), 'documents': len(set(docs))}
    names = [*sides, *([] if old is None else ['difference'])]
    if len(set(truth.tolist())) < 2:
        return {**out, **{f'{n}{end}': None for n in names for end in ('', '_interval')}}

    def kappa(said):
        return lambda i: d116._cohen_kappa(truth[i], said[i], classes)
    metrics = {n: kappa(x) for n, x in sides.items()}
    if old is not None:
        metrics['difference'] = lambda i: metrics['new'](i) - metrics['old'](i)
    for n in names:
        out |= {n: metrics[n](np.arange(len(truth))), f'{n}_interval': _interval(docs, metrics[n])}
    return out


class Side(NamedTuple):
    """One population. Every array has one place for each sentence, in the order of its label table."""
    part: str
    docs: np.ndarray
    folds: np.ndarray | None  # (a) only: the fold that held the sentence out
    arxiv: np.ndarray | None  # (b) only
    stored: dict              # head -> class of the stored agreed label, -1 without one
    truth: dict               # head -> class of the new agreed label, -1 without one
    new: dict                 # head -> N's probabilities, (3, sentences, classes) or (5, 3, sentences, classes)
    old: dict                 # the same of O


def _classes(h: str) -> list:
    return list(ROLE_CLASSES if h == 'role' else mtm.MARK_CLASSES)


def _codes(rows: list, h: str) -> np.ndarray:
    """The class of the agreed label of each row by the label rule, or -1."""
    code = {c: k for k, c in enumerate(_classes(h))}
    cells = [r['role'] if h == 'role' else r['marks'][h] for r in rows]
    return np.array([code.get(rl.agreed(rl.label_cell('role' if h == 'role' else 'mark', c['A'], c['B'])), -1) for c in cells])


def _said(side: Side, h: str, probs: np.ndarray) -> np.ndarray:
    """The class from mean probabilities: the larger one; a mark on (b) from 0.50 on. So MV-84 and OOD-01 read them."""
    return (probs[:, 1] >= 0.5).astype(np.int64) if side.part == 'public' and h != 'role' else probs.argmax(1)


def _mean(side: Side, probs: np.ndarray) -> np.ndarray:
    return probs.mean(axis=0 if side.part == 'private' else (0, 1))


def _sides(at: At, labels: Labels, meta: dict, new: dict) -> dict:
    """Both populations, after the stored figures of MV-84 and OOD-01 are reproduced against the stored labels."""
    plan, old = mv122._mv84_oof(at.data.mv122())
    place = _places(plan)
    index = np.array([place[_key(r)] for r in labels.discovery])
    old = {h: old[h][:, index] for h in ('role', *KEPT)}
    heads = ('role', *labels.marks)
    if any(new[f'private__{h}'].shape != (len(SEEDS), len(plan.doc_of_sent), len(_classes(h))) for h in heads):
        raise _refuse('the new private predictions do not line up with MV-84')
    if mtm._sha256_obj([list(_key(r)) for r in labels.public]) != meta['public_keys_sha256']:
        raise _refuse("the new public predictions do not line up with OOD-01's table")
    with np.load(Path(at.data.ood_dir) / 'mv84_predictions.npz', allow_pickle=False) as held:
        public_old = {h: held[f'shared__{h}'] for h in ('role', *KEPT)}
    n_public = (len(FOLDS), len(SEEDS), len(labels.public))
    if any(x.shape != (*n_public, len(_classes(h))) for h, x in (
            *public_old.items(), *((h, new[f'public__{h}']) for h in heads))):
        raise _refuse("public predictions do not line up with OOD-01's table")

    def has(part, h):
        return f'{part}/{h}' not in labels.about['not_measured']
    out = {
        'private': Side('private', np.array([r['doc'] for r in labels.discovery]), np.array([r['fold'] for r in labels.discovery]),
                        None, {h: _codes(labels.stored['discovery'], h) for h in ('role', *KEPT)},
                        {h: _codes(labels.discovery, h) for h in heads},
                        {h: new[f'private__{h}'][:, index] for h in heads}, old),
        'public': Side('public', np.array([r['doc'] for r in labels.public]), None,
                       np.array([r['super_domain'] == 'stem_arxiv' for r in labels.stored['public']]),
                       {h: _codes(labels.stored['public'], h) for h in ('role', *KEPT)},
                       {h: _codes(labels.public, h) for h in heads if has('public', h)},
                       {h: new[f'public__{h}'] for h in heads}, public_old)}
    figures = {'private': mtm._load_json(Path(at.data.mv84_dir) / 'results.json', 'mv84/results.json')['heads'],
               'public': mtm._load_json(Path(at.data.ood_dir) / 'results.json', 'ood01/results.json')['mv84_zero_shot']}
    for h in ('role', *KEPT):
        want = {'private': figures['private'][h]['arms']['shared']['figure'],
                'public': figures['public']['overall_role_kappa'] if h == 'role' else figures['public']['marks'][h]['kappa_050']}
        for part, side in out.items():
            keep = side.stored[h] >= 0
            got = d116._cohen_kappa(side.stored[h][keep], _said(side, h, _mean(side, side.old[h]))[keep], len(_classes(h)))
            t126._reproduces(f'{h} on {part}', got, want[part])
    return out


def _figures(side: Side, h: str, keep: np.ndarray | None = None, one: int | None = None) -> dict | None:
    """One reading of one head; None where the population has no label for it. ``one``: this class against the rest."""
    if h not in side.truth:
        return None
    truth, at = side.truth[h], side.truth[h] >= 0
    if keep is not None:
        at = at & keep
    its = [truth, _said(side, h, _mean(side, side.new[h])), *([_said(side, h, _mean(side, side.old[h]))] if h in side.old else [])]
    its = [x[at] if one is None else (x[at] == one).astype(np.int64) for x in its]
    got = reading(side.docs[at].tolist(), its[0], its[1], len(_classes(h)) if one is None else 2, *its[2:])
    return got if one is None and h == 'role' else {'positives': int((its[0] == 1).sum()), **got}


def _by_change(side: Side) -> dict:
    """The role on the sentences whose agreed role changed, stayed, or is new (no agreed role before)."""
    old, new, out = side.stored['role'], side.truth['role'], {}
    said = {'new': side.new['role'], 'old': side.old['role']}
    for name, keep in (('changed', (old >= 0) & (old != new)), ('same', old == new), ('newly_agreed', old < 0)):
        at = keep & (new >= 0)
        right = {f'{k}_right': float((_said(side, 'role', _mean(side, p))[at] == new[at]).mean()) if at.any() else None
                 for k, p in said.items()}
        out[name] = {**_figures(side, 'role', keep), **right}
    return out


def _single(side: Side, h: str) -> tuple:
    """Kappas without an interval: of each seed place over all folds, and of each of the 15 models alone."""
    truth, classes, at = side.truth[h], len(_classes(h)), side.truth[h] >= 0
    seeds, models = {}, {}

    def kappa(probs, keep):
        return d116._cohen_kappa(truth[keep], _said(side, h, probs)[keep], classes) if keep.any() else None
    for name, probs in (('new', side.new[h]), *([('old', side.old[h])] if h in side.old else [])):
        places = range(len(SEEDS))
        if side.part == 'private':
            seeds[name] = [kappa(probs[p], at) for p in places]
            models[name] = [[kappa(probs[p], at & (side.folds == k)) for p in places] for k in FOLDS]
        else:
            seeds[name] = [kappa(probs[:, p].mean(axis=0), at) for p in places]
            models[name] = [[kappa(probs[k, p], at) for p in places] for k in FOLDS]
    return seeds, models


def evaluate(at: At = PRODUCTION) -> dict:
    out = Path(at.out)
    if (out / 'results.json').exists():
        raise _refuse('results.json exists')
    meta = mtm._load_json(out / 'score' / 'score.json', 'score/score.json')
    npz = out / 'score' / 'predictions.npz'
    if not npz.is_file() or mtm._sha256_file(npz) != meta['predictions_sha256']:
        raise _refuse('score/predictions.npz is missing or changed since score.json')
    labels, isolation = _start(at)
    if meta['freeze_sha256'] != mtm._sha256_file(out / 'freeze.json'):
        raise _refuse('the predictions were made under another freeze')
    if meta['labels'] != labels.about:
        raise _refuse('the predictions come from other labels than origin/main names now')
    with np.load(npz, allow_pickle=False) as held:
        sides = _sides(at, labels, meta, {k: held[k] for k in held.files})

    role = {part: _figures(side, 'role') for part, side in sides.items()}
    marks = {part: {m: _figures(side, m) for m in KEPT} for part, side in sides.items()}
    new_heads = {h: {part: _figures(side, h) for part, side in sides.items()} for h in labels.marks if h not in KEPT}
    first = {'role': role_reading(*(role[p]['difference_interval'] for p in PARTS)),
             'marks': marks_reading({p: {m: r['difference_interval'] for m, r in its.items()} for p, its in marks.items()})}
    readings = {**first, 'new_heads': {h: head_reading(x['private']['new'], x['private']['new_interval'])
                                       for h, x in new_heads.items()}, 'leads_to': leads_to(first['role'], first['marks'])}
    heads, public = ('role', *labels.marks), sides['public']
    single = {part: {h: _single(side, h) for h in heads if h in side.truth} for part, side in sides.items()}
    beside = {
        'each_role': {part: {r: _figures(side, 'role', one=k) for k, r in enumerate(t126.ROLES)} for part, side in sides.items()},
        'role_by_change': {part: _by_change(side) for part, side in sides.items()},
        'by_source': {name: {h: _figures(public, h, keep) for h in heads}
                      for name, keep in (('arxiv', public.arxiv), ('books', ~public.arxiv))},
        'each_seed': {part: {h: x[0] for h, x in its.items()} for part, its in single.items()},
        'each_model': {part: {h: x[1] for h, x in its.items()} for part, its in single.items()},
    }
    results = {
        'row': ROW, 'gate': GATE, 'disclaimer': DISCLAIMER, 'freeze_sha256': meta['freeze_sha256'],
        'predictions_sha256': meta['predictions_sha256'], 'labels': labels.about, 'isolation': isolation,
        'bootstrap': {'draws': DRAWS, 'seed': SEED}, 'margin': MARGIN, 'readings': readings,
        'role': role, 'marks': marks, 'new_heads': new_heads, 'beside': beside,
        'read_by_the_readings': ['role', 'marks', 'new_heads/*/private'], 'lease': mts._gq_lease(), 'cloud_spend_usd': 0.0,
    }
    results = json.loads(json.dumps(results, allow_nan=False))  # a non-finite figure stops here, before the file exists
    mtm._atomic_json(out / 'results.json', results)
    return results


# --- step 1: the freeze -------------------------------------------------------------------------------------------

DISCLAIMER = (
    'LLM-built and provisional (D-110, D-112): both the training labels and the reference are two local language models that '
    'agree. No expert or operator judged a sentence, it is no gate pass, and it changes no flag, gate or default. The locked '
    'private test_half is not read.')
RULES = {
    'role': ['worse iff the upper end of N minus O is under 0 on (a) or on (b); read first',
             f'better iff the lower end is above 0 on (a) and above -{MARGIN} on (b)', 'no clear difference otherwise'],
    'seven_kept_marks': [f'harmed iff the upper end of any of the 14 differences is under -{MARGIN}',
                         f'safe iff every lower end is above -{MARGIN}', 'uncertain otherwise'],
    'each_new_head': [f'usable iff its kappa on (a) is at least {USABLE} and its lower end at least {USABLE_LOW}',
                      'weak otherwise; (b) stands beside it'],
    'leads_to': ['planner_decides iff the role is worse or a kept mark is harmed; then MV-122\'s checkpoint stays',
                 'production_checkpoint otherwise, in a freeze of its own; a weak head is in it but is not shown by the product'],
    'figures': 'unrounded; None, NaN, inf, bool, text, a missing figure or an interval with its ends reversed stops evaluate, '
               'and no results.json is written',
    'valid_run_first': [
        'fit and score: a stored MV-84 model read by this scorer gives another role label than OOD-01 stored on at most '
        f'{t126.MAX_PROBE_LABEL_DIFFERENCE:.1%} of the public sentences',
        f'fit and score: every selected model reaches training agreement {t126.MIN_TRAIN_FLOOR} on every head (MV-84)',
        f'evaluate: the 16 stored kappas of MV-84 and OOD-01 are reproduced within {t126.BASELINE_ATOL} against the stored labels',
        'evaluate: every bootstrap draw is finite'],
    'how_it_may_be_read': 'O never saw the new wording, so "better" says that the retraining took the new labels up, not that '
                          'the labels are right. "uncertain" is neither harm nor its absence.',
}
SPEC = {
    'recipe': {
        'unchanged_from_mv84': 'encoder and its files, bf16, sdpa, 2,048 tokens, no heading or paragraph marks, arm shared, learning '
                               'rate 5e-5, 24 epochs, warm-up 0.1, one section an update, weight decay 0.01, betas, epsilon, '
                               'clipping at 1.0, dropout 0.1, the five document folds, the seeds, no top-up in training',
        'seeds': list(SEEDS), 'replacement_seeds': list(t126.REPLACEMENT_SEEDS), 'folds': list(FOLDS), 'base_fits': 15,
        'heads': {end: list(heads) for end, heads in HEADS.items()},
        'loss_weights': {end: {'role': 1.0, 'each_mark': f'1/{len(heads) - 1}'} for end, heads in HEADS.items()},
        'mark_pos_weights': 'none; boosted had the only one and has no head',
        'targets': "MV-84's label rule: one label, or split 0.5/0.5 where the readers differ, or none",
        'stall': 'at epoch 12 of 24 a head with at least 0.95 of the loss of a constant guess is stalled; the next of the '
                 'replacement seeds takes its place for this head, at most three; fewer than 3 usable seeds: refused',
        'public_rows': 'never train',
    },
    'other_differences_from_mv84_beside_the_labels': [
        'boosted and scope_or_limitation have no head and one or two new marks have one, so the shared encoder is trained on '
        'another set of tasks',
        'eight marks: each weighs 1/8 and not 1/9; nine marks: 1/9 as before',
        "boosted's positive weight of 10 is gone with its head",
        'the same seed does not give the same run: fewer or more heads are drawn before the dropout, so the start of the later '
        'heads and all dropout masks differ; the order of the sections is the same',
    ],
    'labels': {
        'tables': f'docs/{TABLE_RECORD} on origin/main, one whole line for each of the two files: <sha256><two spaces><name>',
        'mark_end': {'where': 'docs/decisions.md on origin/main, exactly one of the two, once and alone on its line', **MARK_LINES},
        'added_mark': f'docs/{LABEL_RECORD} on origin/main, the same form of line for label-discovery.jsonl and '
                      'label-public.jsonl; "not-measured" in the place of the digest is taken for the public file only',
        'not_measured': f'no column in a table. The role in either part: no fit. {OWN} in the discovery table: no head. '
                        f'{OWN} or {LIMITS} in the public part only: the head is trained and has no figure on (b)',
    },
    'populations': {
        'a_private': "MV-84's 6,037 sentences, out of fold, mean of 3 seeds", 'b_public': "OOD-01's 3,360 sentences, mean of 15 models",
        'reference': 'the new labels on which both readers agree; an agreed other counts as a class of the role, as in MV-84',
        'class': 'the larger one; a mark on (b) from 0.50 on', 'baseline': "MV-84's stored predictions, not refitted"},
    'bootstrap': {'unit': 'whole document', 'draws': DRAWS, 'seed': SEED, 'interval': [0.025, 0.975],
                  'pairing': 'N and O are read on the same draw, and every figure on the same seed'},
    'margin': MARGIN,
    'beside_deciding_nothing': ['each role against the rest', 'the role by change of the agreed role', 'arXiv and books apart',
                                'each seed and each single model alone', 'what the design can detect'],
}
BLIND = {'step2_run': False, 'labels_read': False, 'upstream_files_parsed_by_freeze': False, 'model_weights_loaded': False,
         'gpu_fits_run': 0, 'requests_sent': 0, 'cloud_spend_usd': 0.0}
STEP2_NAMES = {'freeze.json', 'score', 'results.json', *(f'fold-{k}' for k in FOLDS)}

# MV-126's published intervals of a difference from the same MV-84 predictions (d119-mv126-topup-effect-results-r313.md):
# the role on (a) and on all public sentences; the marks on (a) and on 1,372 of the 3,360 public sentences.
PUBLISHED = {
    'role': {'private': (-.0138, .0015), 'public': (-.0217, .0245)},
    'private': {'hedged': (-.0178, .0115), 'cites_source': (-.0073, .0213), 'quantified': (-.0201, .0057),
                'evaluative': (-.0072, .0130), 'comparative_or_contrastive': (-.0786, .0021),
                'causal_or_explanatory': (-.0120, .0102), 'signposting_or_metadiscourse': (-.0060, .0373)},
    'public': {'hedged': (-.0867, .0359), 'cites_source': (-.0496, -.0073), 'quantified': (-.0494, .0373),
               'evaluative': (-.0611, .0062), 'comparative_or_contrastive': (-.1871, -.0666),
               'causal_or_explanatory': (-.0529, .0205), 'signposting_or_metadiscourse': (-.0621, .0300)},
}
# Measured: seconds of the three fits of a fold in MV-84 and the slowest second an update in MV-126; card memory in MB.
MEASURED = {
    'mv84_seconds_by_fold': [2866.7, 3701.4, 3567.3, 2837.5, 3749.3], 'mv84_updates_per_fit': [6720, 6456, 7536, 6720, 6456],
    'mv126_slowest_seconds_per_update': 0.195, 'mv126_seconds_all_folds': 36022.7, 'peak_vram_mb': 7852.18,
    'mv126_parity_seconds': 29, 'mv126_score_seconds': 591.5,
}


def detectable() -> dict:
    """What the design can be expected to see, from published figures only."""
    def about(ends, scale=1.0):
        half = (ends[1] - ends[0]) / 2 * scale
        return {'half_width': round(half, 4), 'detectable_at_80_percent_power': round(half / 1.96 * (1.96 + 0.8416), 4)}

    def mark(ends, scale=1.0):
        got = about(ends, scale)
        return {**got, 'could_read_safe_without_a_change': got['half_width'] < MARGIN}
    scale = math.sqrt(1372 / 3360)
    return {
        'role': {p: about(x) for p, x in PUBLISHED['role'].items()},
        'marks': {m: {'private': mark(PUBLISHED['private'][m]), 'public': mark(PUBLISHED['public'][m], scale)} for m in KEPT},
        'method': 'half the width of the interval that MV-126 published for a difference from the same MV-84 predictions; the '
                  'marks on (b) are scaled from 1,372 to 3,360 sentences by the square root',
        'limits': 'MV-126 had a top-up, one failed seed and the old labels; documents and not sentences are the unit; how many '
                  'sentences agree under the new labels is not known'}


def hours() -> dict:
    """Card time of a fold of three fits: as MV-84 took, and at MV-126's slowest rate."""
    rate = MEASURED['mv126_slowest_seconds_per_update']
    return {'fold_minutes_as_mv84': [round(s / 60) for s in MEASURED['mv84_seconds_by_fold']],
            'fold_minutes_at_the_slowest_rate': [round(3 * n * rate / 60) for n in MEASURED['mv84_updates_per_fit']],
            'card_hours_as_mv84': round(sum(MEASURED['mv84_seconds_by_fold']) / 3600, 1),
            'card_hours_at_the_slowest_rate': round(sum(3 * n * rate for n in MEASURED['mv84_updates_per_fit']) / 3600, 1)}


def step2_commands() -> dict:
    """Every command of step 2 in its order. The five folds are queued together, so that both cards can work."""
    dead = 'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none'

    def command(stage, threads, estimate, gpu=False):
        return (f'/work/gpuqueue/bin/gq run {"-c gpu.3090:1 " if gpu else ""}-c cpu:{threads} -e {estimate} '
                f'-n "embed-write MV-135 {stage.replace("--", "")}" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS={threads} '
                f'OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} PYTHONDONTWRITEBYTECODE=1 {dead} '
                f'{"HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO " if gpu else ""}'
                f'{mv122.TRAIN_PYTHON if gpu else mv122.GATE_PYTHON} -m experiments.{GATE} {stage}')
    return {'ready': 'git fetch -q origin main && ' + command('ready', 1, '3m'),
            'verify_freeze': command('verify-freeze', 1, '3m'),
            **{f'fit_fold_{k}': command(f'fit --fold {k}', 2, '85m', gpu=True) for k in FOLDS},
            'score': command('score', 2, '20m', gpu=True), 'evaluate': command('evaluate', 1, '5m')}


def upstream(at: At) -> dict:
    """Every file that is not code: group -> name -> path."""
    d = at.data
    folders = {'mv84': d.mv84_dir, 'ood01': d.ood_dir, 'mv40': d.mv40_dir, 'mv33': d.mv33_dir, 'modernbert_large': d.model_dir}
    return {group: {'d159_relabel.json': Path(at.mv134_record)} if group == 'mv134_record' else
            {name: Path(folders[group]) / name for name in names} for group, names in EXPECTED_SHA256.items()}


def upstream_hashes(at: At) -> dict:
    """SHA-256 of raw bytes; nothing is parsed."""
    out = {}
    for group, files in upstream(at).items():
        out[group] = {}
        for name, path in files.items():
            if not path.is_file():
                raise _refuse(f'{group}/{name} is missing')
            out[group][name] = mtm._sha256_file(path)
            if at.data.expected_sha256 is not None and at.data.expected_sha256[group][name] != out[group][name]:
                raise _refuse(f'{group}/{name} differs from its published sha256')
    return out


def code_hashes() -> dict:
    """Every repository file that importing this module loads."""
    return {name: mtm._sha256_file(REPO / name) for name in t126.code_files(REPO, f'experiments/{GATE}.py')}


def _body(at: At) -> dict:
    return json.loads(json.dumps({
        'gate': GATE, 'row': ROW, 'decision': 'D-159, D-161, D-162', 'provisional': True, 'not_a_gate_pass': True,
        'disclaimer': DISCLAIMER, **BLIND, **SPEC, 'readings': RULES, 'detectable': detectable(), 'measured': MEASURED,
        'card_time': hours(), 'step2_precondition': 'An independent D-034 review of this freeze is passed and it is merged; '
        'MV-134 is audited and its results are merged; a decision says how MV-136 ended. ready checks all but the reviews.',
        'step2_commands': step2_commands(), 'code_sha256': code_hashes(), 'upstream_sha256': upstream_hashes(at)}))


def freeze(at: At = PRODUCTION) -> dict:
    """Write one private file and the tracked record. Nothing upstream is parsed, and a second freeze gives the same bytes."""
    out = mts._check_private_out(at.out)
    if out.exists() and {p.name for p in out.iterdir()} - {'freeze.json'}:
        raise _refuse('the output folder already holds files other than freeze.json')
    body = _body(at)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mtm._atomic_json(out / 'freeze.json', body)
    digest = mtm._sha256_file(out / 'freeze.json')
    mtm._atomic_json(at.record, {'status': 'frozen', 'freeze_sha256': digest, **body})
    return {'ok': True, 'freeze_sha256': digest, 'record_sha256': mtm._sha256_file(at.record)}


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Compute everything again and refuse on any difference, also between 0, 0.0 and false."""
    out = Path(at.out)
    held = mtm._load_json(out / 'freeze.json', 'freeze.json')
    present = sorted(p.name for p in out.iterdir())
    if not allow_step2 and present != ['freeze.json']:
        raise _refuse(f'the folder of step 1 must hold strictly freeze.json, found {present}')
    if set(present) - STEP2_NAMES:
        raise _refuse(f'unexpected files in the output folder: {sorted(set(present) - STEP2_NAMES)}')
    changed = t126._changed(held, _body(at))
    if changed:
        raise _refuse(f'changed since freeze.json: {changed}')
    digest = mtm._sha256_file(out / 'freeze.json')
    record = mtm._load_json(at.record, 'preregistration record')
    if mv122._canonical(record) != mv122._canonical({'status': 'frozen', 'freeze_sha256': digest, **held}):
        raise _refuse('the preregistration record does not match freeze.json')
    return {'ok': True, 'files': present, 'freeze_sha256': digest, 'record_sha256': mtm._sha256_file(at.record),
            'code_files': len(held['code_sha256']), 'upstream_files': sum(map(len, held['upstream_sha256'].values()))}


# --- the commands -------------------------------------------------------------------------------------------------

def check_modules() -> None:
    """Refuse if the run has loaded a module of this repository that is not pinned. An installed environment is none, wherever
    it lies; PyTorch gives some modules a bare name such as '_ops.py', which is no file here."""
    loaded = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, '__file__', None)}
    envs = {e for e in (Path(p).resolve() for p in (sys.prefix, sys.exec_prefix)) if e.is_relative_to(REPO) and e != REPO}
    own = {p.relative_to(REPO) for p in loaded if p.is_relative_to(REPO) and p.is_file() and not envs & set(p.parents)}
    extra = sorted({p.as_posix() for p in own if not {'site-packages', 'dist-packages'} & set(p.parts)} - set(code_hashes()))
    if extra:
        raise _refuse(f'the run loaded repository modules that the freeze does not pin: {extra}')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'ready', 'fit', 'score', 'evaluate'):
        p = sub.add_parser(name)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2', action='store_true', help='accept the files that step 2 writes')
        if name == 'fit':
            p.add_argument('--fold', type=int, required=True, choices=FOLDS)
    args = parser.parse_args(argv)
    check_modules()
    run = {'freeze': freeze, 'verify-freeze': lambda: verify_freeze(allow_step2=args.allow_step2), 'ready': ready,
           'fit': lambda: fit(args.fold), 'score': score, 'evaluate': evaluate}[args.command]
    got = run()
    print(json.dumps(got, indent=2, ensure_ascii=False, allow_nan=False))
    check_modules()
    return 0 if args.command != 'ready' or all(x is True for x in got.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
