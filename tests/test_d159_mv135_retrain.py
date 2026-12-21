"""Offline tests for experiments.d159_mv135_retrain (MV-135 step 1).

Invented tables and a fake engine only. No socket connects, and the gateway's address and key are dead, so no test and no
deliberate fault can reach a reader. No model is loaded and nothing is fitted.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from experiments import d116_public_ood_eval as d116
from experiments import d119_mv126_topup_effect as t126
from experiments import d159_mv135_retrain as exp
from experiments import move_tagger_multi as mtm
from tests import test_d119_mv126_topup_effect as fx

REPO = Path(__file__).resolve().parents[1]
KEPT = ['hedged', 'cites_source', 'quantified', 'evaluative', 'comparative_or_contrastive', 'causal_or_explanatory',
        'signposting_or_metadiscourse']
OWN, LIMITS = 'states_own_conclusion', 'states_a_limitation'
ROLES = ['propose_or_recommend', 'state_limitation_or_caveat', 'compare_or_contrast', 'define_or_classify',
         'describe_method_or_procedure', 'report_finding_or_observation', 'explain_mechanism_or_cause',
         'provide_background_or_context']
CLASSES = [*ROLES, 'other']
ADDED, DROPPED = (f'{word}: {LIMITS}' for word in ('Mark-Added', 'Mark-Dropped'))  # never alone on a line of any file
NAN, INF = float('nan'), float('inf')


def cell(kind, a, b):
    """The label rule of the row, written out."""
    if a in (None, 'unsure') or b in (None, 'unsure'):
        soft = None
    elif kind == 'role':
        soft = {a: 1.0} if a == b else {a: 0.5, b: 0.5}
    else:
        soft = {'yesyes': 1.0, 'nono': 0.0}.get(a + b, 0.5)
    return {'A': a, 'B': b, 'soft': soft}


def rows_of(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines()]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


TEMPLATES = tempfile.TemporaryDirectory()


def fixture(root: Path, **kw) -> t126.Inputs:
    """A copy of MV-126's fixture, built once for each kind; its links become files, so no copy can reach another."""
    held = Path(TEMPLATES.name) / f'kind-{sorted(kw.items())}'
    if held not in BUILT:
        BUILT[held] = fx.build_fixture(held, **kw)
    shutil.copytree(held, root, symlinks=False)
    return t126.Inputs(**{k: root / v.relative_to(held) if isinstance(v, Path) else v for k, v in BUILT[held].__dict__.items()})


BUILT = {}


class World:
    """MV-84's, OOD-01's and MV-134's files in small, and a git checkout whose origin/main can be set."""

    def __init__(self, root: Path, *, seed=11, reverse=False, **kw):
        self.root, self.rng, self.reverse = root, np.random.default_rng(seed), reverse
        self.data = fixture(root / 'in', **kw)
        if reverse:  # the table in another order than the sections, as a table with unread sentences between is
            path = self.data.mv84_dir / 'table_compat.jsonl'
            write_rows(path, rows_of(path)[::-1])
        (root / 'repo/docs/discovery').mkdir(parents=True)
        (root / 'repo/rec').mkdir()
        record = root / 'repo/rec/d159_relabel.json'  # a copy: tests write into every pinned file
        record.write_bytes((REPO / 'experiments/preregistration/d159_relabel.json').read_bytes())
        self.at = exp.At(out=root / 'out', record=root / 'repo/rec/mv135.json', data=self.data, mv134=root / 'mv134',
                         mv134_record=record, mv136=root / 'mv136', docs=root / 'repo/docs')
        self.stored = {'discovery': rows_of(self.data.mv84_dir / 'table_compat.jsonl'),
                       'public': rows_of(self.data.ood_dir / 'table_compat.jsonl')}
        self.tables = {'discovery': [self.discovery_row(r) for r in self.stored['discovery']],
                       'public': [self.public_row(r) for r in self.stored['public']]}
        self.limits = {part: [{**{k: r[k] for k in ('doc', 'section', 'sentence')}, 'source': 'x',
                               'marks': {LIMITS: self.new_mark()}} for r in rows] for part, rows in self.tables.items()}

    def new_role(self, old):
        u, other = self.rng.random(), CLASSES[int(self.rng.integers(9))]
        old = old if old in CLASSES else 'other'
        a, b = (old, old) if u < .6 else (other, other) if u < .8 else (old, other) if u < .95 else (old, None)
        return cell('role', a, b)

    def new_mark(self):
        u = self.rng.random()
        return cell('mark', *(('yes', 'yes') if u < .3 else ('no', 'no') if u < .8 else ('yes', 'no') if u < .95
                              else ('unsure', 'no')))

    def discovery_row(self, r):
        marks = {m: copy.deepcopy(c) for m, c in r['marks'].items() if m in KEPT}
        return {**{k: v for k, v in r.items() if k not in ('role', 'marks')}, 'role': self.new_role(r['role']['A']),
                'marks': {**marks, OWN: self.new_mark()}}

    def public_row(self, r):
        marks = {m: cell('mark', r['marks'][m]['A'], r['marks'][m]['B']) for m in KEPT}
        return {'doc': r['doc'], 'section': r['section'], 'sentence': r['index'], 'area': r['domain'], 'source': 'x',
                'use': 'main', 'counts': False, 'top_up': [], 'fold': None, 'training': 'never',
                'role': self.new_role(r['role']['A']), 'marks': {**marks, OWN: self.new_mark()}}

    def git(self, *args):
        subprocess.run(['git', '-c', 'user.name=x', '-c', 'user.email=x@example.org', '-c', 'commit.gpgsign=false', *args],
                       cwd=self.root / 'repo', check=True, capture_output=True)

    def lines(self, folder, names, instead=()):
        return ''.join(f'{dict(instead).get(n) or mtm._sha256_file(folder / n)}  {n}\n' for n in names)

    def write(self):
        for part in ('discovery', 'public'):
            write_rows(self.at.mv134 / f'table-{part}.jsonl', self.tables[part])
            write_rows(self.at.mv136 / f'label-{part}.jsonl', self.limits[part])

    def merge(self, *, decision=DROPPED, tables=None, labels=None, record=True):
        """Put this row's record, MV-134's and MV-136's records and the decision on origin/main."""
        for path, text in (
                (exp.TABLE_RECORD, '# Results\n\n' + self.lines(self.at.mv134, exp.TABLES.values())
                 if tables is None else tables),
                (exp.LABEL_RECORD, '# Labels\n\n' + self.lines(self.at.mv136, exp.LABEL_FILES.values())
                 if labels is None else labels)):
            path = self.at.docs / path
            path.unlink(missing_ok=True)
            if text:
                path.write_text(text, encoding='utf-8')
        (self.at.docs / 'decisions.md').write_text(f'# Decisions\n\n## D-999\n\n{decision}\n', encoding='utf-8')
        held = self.at.record.read_bytes()
        if not record:
            self.at.record.write_bytes(held + b' ')
        if not (self.root / 'repo/.git').exists():
            self.git('init', '-q')
        self.git('add', '-A')
        self.git('commit', '-q', '--allow-empty', '-m', 'x')
        self.git('update-ref', 'refs/remotes/origin/main', 'HEAD')
        self.at.record.write_bytes(held)


class Engine(fx.FakeEngine):
    """MV-126's fake engine with a model of its own for each fold, so that a prediction shows which fold's model made it."""

    def fit(self, units, arm, heads, fold, seed, config):
        net, info = super().fit(units, arm, heads, fold, seed, config)
        return {'seed': net['seed'] + 1000 * fold}, info


class Offline(unittest.TestCase):
    def setUp(self):
        def no(*a, **kw):
            raise AssertionError('a test tried to open a connection')
        dead = {'GQ_LEASE_ID': 'test-lease', 'LOCAL_LLM_BASE_URL': 'http://127.0.0.1:9', 'LOCAL_LLM_API_KEY': 'invented',
                'LLAMASWAP_URL': 'http://127.0.0.1:9', 'LLAMASWAP_API_KEY': 'invented'}
        for patch in (mock.patch.dict(os.environ, dead), mock.patch.object(socket.socket, 'connect', no),
                      mock.patch.object(socket.socket, 'connect_ex', no), mock.patch.object(socket, 'create_connection', no)):
            patch.start()
            self.addCleanup(patch.stop)

    def refuses(self, words, f, *args, **kw):
        with self.assertRaisesRegex(SystemExit, words):
            f(*args, **kw)


class Base(Offline):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp, self.engines, self.n = Path(tmp.name), [], itertools.count()

    def world(self, edit=None, merge=True, frozen=True, **kw):
        w = World(self.tmp / f'w{next(self.n)}', **{k: kw.pop(k) for k in ('seed', 'reverse', 'test_doc_in_discovery') if k in kw})
        if edit:
            edit(w)
        w.write()
        if frozen:
            exp.freeze(w.at)
        if merge:
            w.merge(**kw)
        return w

    def fit(self, w, fold, **engine):
        def factory(plan, device=None):
            self.engines.append(Engine(plan, **engine))
            return self.engines[-1]
        return exp.fit(fold, w.at, engine_factory=factory)

    def labels(self, w):
        return exp.load_labels(w.at, {'locked-00'})


class MarkEnd(Offline):
    def test_exactly_one_of_the_two_lines(self):
        self.assertEqual(exp.mark_end(f'# D\n\n{ADDED}\n'), 'added')
        self.assertEqual(exp.mark_end(f'{DROPPED}'), 'dropped')
        quoted = f'the line `{ADDED}` is quoted, and so is `{DROPPED}`.\n- {ADDED}\n'
        self.assertEqual(exp.mark_end(f'{quoted}{DROPPED}\n'), 'dropped')
        for text in ('', quoted, f'{ADDED}\n{DROPPED}\n', f'{ADDED}\ntext\n{ADDED}\n', f'{DROPPED}\n{DROPPED}\n',
                     f' {ADDED}\n', f'{ADDED} \n', f'{ADDED}\n {DROPPED}\n', f'{DROPPED}\r\n', f'{ADDED}.\n',
                     f'{ADDED.lower()}\n', f'{ADDED}_x\n'):
            with self.subTest(text=text):
                self.refuses('MV-136', exp.mark_end, text)

    def test_no_file_of_this_row_holds_either_line_alone(self):
        for name in ('experiments/d159_mv135_retrain.py', 'tests/test_d159_mv135_retrain.py',
                     'experiments/preregistration/d159_mv135_retrain.json', 'docs/discovery/mv135-retrain-r313.md'):
            lines = {x.strip() for x in (REPO / name).read_text(encoding='utf-8').splitlines()}
            self.assertFalse(lines & {ADDED, DROPPED}, name)


class PinnedLines(Offline):
    def test_the_one_form(self):
        names, a, b = ('x.jsonl', 'y.jsonl'), 'a' * 64, 'b' * 64
        good = f'# R\n\n```text\n{a}  x.jsonl\n{b}  y.jsonl\n```\nSee `{b}  x.jsonl`.\n'
        self.assertEqual(exp.pinned(good, names), {'x.jsonl': a, 'y.jsonl': b})
        self.assertEqual(exp.pinned(good + f'{a}  x.jsonl\n', names), {'x.jsonl': a, 'y.jsonl': b})
        self.assertEqual(exp.pinned(f'{a}  x.jsonl\nnot-measured  y.jsonl\n', names, may_miss=('y.jsonl',)),
                         {'x.jsonl': a, 'y.jsonl': None})
        for bad in (f'{a}  x.jsonl\n', f'{good}{b}  x.jsonl\n', f'{a} x.jsonl\n{b}  y.jsonl\n', f'- {a}  x.jsonl\n{b}  y.jsonl\n',
                    f'{a[:63]}  x.jsonl\n{b}  y.jsonl\n', f'{a.upper()}  x.jsonl\n{b}  y.jsonl\n',
                    f'{a}  x.jsonl\nnot-measured  y.jsonl\n', f'{a}  x.jsonl\n{b}  y.jsonl and more\n'):
            with self.subTest(bad=bad):
                self.refuses('line', exp.pinned, bad, names)
        self.refuses('line', exp.pinned, f'not-measured  x.jsonl\n{b}  y.jsonl\nnot-measured  y.jsonl\n', names,
                     may_miss=names)


class Recipe(Base):
    def test_heads_and_weights_in_every_case(self):
        old = fx.fx._mv84_config()
        before = copy.deepcopy(old)
        for new, share in (([OWN], 1 / 8), ([OWN, LIMITS], 1 / 9), ([], 1 / 7), ([LIMITS], 1 / 8)):
            marks = [*KEPT, *new]
            with self.subTest(new=new):
                got = exp.recipe(old, marks)
                self.assertEqual(got['heads'], {'active': ['role', *marks], 'skip_marks': [], 'mark_pos_weights': {},
                                                'loss_weights': {'role': 1.0, **{m: share for m in marks}}})
                self.assertAlmostEqual(sum(v for h, v in got['heads']['loss_weights'].items() if h != 'role'), 1.0)
                self.assertEqual(got['stall'], {h: {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3}
                                                for h in ['role', *marks]})
                self.assertEqual({k: v for k, v in got.items() if k not in ('heads', 'stall', 'evaluation')},
                                 {k: v for k, v in old.items() if k not in ('heads', 'stall', 'evaluation')})
                self.assertEqual({k: v for k, v in got['evaluation'].items() if k not in ('bars', 'margins')},
                                 {k: v for k, v in old['evaluation'].items() if k not in ('bars', 'margins')})
                mtm.check_config(got, marks)
        self.assertEqual(old, before)
        uneven = copy.deepcopy(old)
        uneven['stall']['hedged']['threshold'] = 0.9
        self.refuses('stall', exp.recipe, uneven, [*KEPT, OWN])

    def test_the_stored_config_is_the_recipe_the_row_names(self):
        self.assertEqual(exp.KEPT, tuple(KEPT))
        self.assertEqual((exp.OWN, exp.LIMITS), (OWN, LIMITS))
        self.assertEqual(exp.HEADS, {'dropped': ('role', *KEPT, OWN), 'added': ('role', *KEPT, OWN, LIMITS)})
        self.assertEqual(len(t126.FOLDS) * len(t126.SEEDS), 15)
        self.assertEqual((exp.DRAWS, exp.SEED, exp.MARGIN), (2000, 135001, 0.02))


class Labels(Base):
    def test_both_ends_of_mv136(self):
        w = self.world()
        got = self.labels(w)
        self.assertEqual(got.marks, (*KEPT, OWN))
        self.assertEqual(got.about['mark_end'], 'dropped')
        self.assertFalse(any(LIMITS in r['marks'] for r in (*got.discovery, *got.public)))

        def shuffle(w):
            for rows in w.limits.values():
                w.rng.shuffle(rows)
        w = self.world(shuffle, decision=ADDED)
        got = self.labels(w)
        self.assertEqual(got.marks, (*KEPT, OWN, LIMITS))
        self.assertEqual(got.about['mark_end'], 'added')
        for part, rows in (('discovery', got.discovery), ('public', got.public)):
            want = {(r['doc'], r['section'], r['sentence']): r['marks'][LIMITS] for r in w.limits[part]}
            self.assertEqual([r['marks'][LIMITS] for r in rows],
                             [want[r['doc'], r['section'], r['sentence']] for r in w.tables[part]])

    def test_a_dropped_mark_needs_no_label_file(self):
        self.assertEqual(self.labels(self.world(labels='')).marks, (*KEPT, OWN))

    def test_fit_refuses_until_mv136_has_ended(self):
        for decision in ('Nothing yet.', f'{ADDED}\n{DROPPED}', f'`{ADDED}`'):
            w = self.world(decision=decision)
            with self.subTest(decision=decision), \
                    mock.patch.object(mtm, '_read_sections', side_effect=AssertionError('text read')):
                self.refuses('MV-136', self.fit, w, 0)
            self.assertIn('MV-136', exp.ready(w.at)['mark_ended'])
        self.assertEqual(self.engines, [])

    def test_fit_refuses_without_the_records_or_the_tables(self):
        def refused(words, w):
            self.refuses(words, self.fit, w, 0)
            self.assertFalse(all(x is True for x in exp.ready(w.at).values()))
            self.assertEqual([p.name for p in w.at.out.iterdir()], ['freeze.json'])
        refused(exp.TABLE_RECORD, self.world(tables=''))
        refused('table-discovery.jsonl', self.world(tables='# Results\n\nnothing\n'))
        refused('own record', self.world(record=False))
        w = self.world()
        with (w.at.mv134 / 'table-public.jsonl').open('a') as fh:
            fh.write(' ')
        refused('table-public.jsonl', w)
        (w.at.mv134 / 'table-public.jsonl').unlink()
        refused('table-public.jsonl', w)
        w = self.world()
        (w.at.mv134 / 'table-discovery.jsonl').write_text('')
        refused('table-discovery.jsonl', w)
        refused(exp.LABEL_RECORD, self.world(decision=ADDED, labels=''))
        w = self.world(decision=ADDED)
        (w.at.mv136 / 'label-public.jsonl').unlink()
        refused('label-public.jsonl', w)
        self.assertEqual(self.engines, [])

    def test_ready_when_all_stands(self):
        for decision in (ADDED, DROPPED):
            got = exp.ready(self.world(decision=decision).at)
            self.assertEqual(set(got), {'own_record', 'tables', 'mark_ended', 'labels'})
            self.assertTrue(all(x is True for x in got.values()), got)

    def test_not_measured(self):
        def without(part, label):
            def edit(w):
                for r in w.tables[part]:
                    if label == 'role':
                        del r['role']
                    else:
                        del r['marks'][label]
            return edit
        for part in ('discovery', 'public'):
            self.refuses('role', self.labels, self.world(without(part, 'role')))
        w = self.world(without('discovery', OWN))
        got = self.labels(w)
        self.assertEqual(got.marks, tuple(KEPT))
        self.assertEqual(got.about['not_measured'], [f'discovery/{OWN}'])
        self.assertEqual(self.fit(w, 0)['heads'], ['role', *KEPT])
        got = self.labels(self.world(without('public', OWN)))
        self.assertEqual((got.marks, got.about['not_measured']), ((*KEPT, OWN), [f'public/{OWN}']))
        w = self.world(without('discovery', OWN), decision=ADDED)
        self.assertEqual(self.labels(w).marks, (*KEPT, LIMITS))

        def partly(w):
            del w.tables['discovery'][3]['marks'][OWN]
        self.refuses('some rows', self.labels, self.world(partly))

        def some_roles(w):
            del w.tables['public'][3]['role']
        self.refuses('some rows', self.labels, self.world(some_roles))

    def test_the_added_mark_not_measured(self):
        w = self.world(decision=ADDED)
        w.merge(decision=ADDED, labels=w.lines(w.at.mv136, exp.LABEL_FILES.values(), {'label-public.jsonl': 'not-measured'}))
        got = self.labels(w)
        self.assertEqual((got.marks, got.about['not_measured']), ((*KEPT, OWN, LIMITS), [f'public/{LIMITS}']))
        self.assertFalse(any(LIMITS in r['marks'] for r in got.public))
        w.merge(decision=ADDED, labels=w.lines(w.at.mv136, exp.LABEL_FILES.values(), {'label-discovery.jsonl': 'not-measured'}))
        self.refuses('line', self.labels, w)

    def test_rows_that_are_not_the_stored_ones_are_refused(self):
        def edits():
            d, p = 'discovery', 'public'
            yield 'order', lambda t: t[d].insert(0, t[d].pop())
            yield 'a row less', lambda t: t[d].pop()
            yield 'a row twice', lambda t: t[p].append(copy.deepcopy(t[p][0]))
            yield 'fold', lambda t: t[d][0].update(fold=(t[d][0]['fold'] + 1) % 5)
            yield 'counts', lambda t: t[d][0].update(counts=False)
            yield 'top-up', lambda t: t[d][0].update(top_up=['role'])
            yield 'an extra field', lambda t: t[d][0].update(training='never')
            yield 'kept mark', lambda t: t[d][0]['marks'].update(hedged=cell('mark', 'unsure', 'no'))
            yield 'kept mark, public', lambda t: t[p][0]['marks'].update(hedged=cell('mark', 'unsure', 'no'))
            yield 'kept mark missing', lambda t: t[d][0]['marks'].pop('hedged')
            yield 'another mark', lambda t: [r['marks'].update(boosted=cell('mark', 'no', 'no')) for r in t[d]]
            yield 'the rule, role', lambda t: t[d][0].update(role={'A': ROLES[0], 'B': ROLES[1], 'soft': {ROLES[0]: 1.0}})
            yield 'the rule, mark', lambda t: t[d][0]['marks'].update({OWN: {'A': 'yes', 'B': 'no', 'soft': 1.0}})
            yield 'the rule, public', lambda t: t[p][0]['marks'].update({OWN: {'A': 'yes', 'B': 'yes', 'soft': 0.5}})
            yield 'no target field', lambda t: t[d][0].update(role={'A': ROLES[0], 'B': ROLES[0]})
            yield 'a name that is no role', lambda t: t[d][0].update(role=cell('role', 'refute', 'refute'))
            yield 'an answer that is none', lambda t: t[d][0]['marks'].update({OWN: {'A': 'maybe', 'B': 'no', 'soft': None}})
            yield 'two public keys swapped', lambda t: [r.update(sentence=x) for r, x in zip(t[p][:2], (
                t[p][1]['sentence'], t[p][0]['sentence']))]
            for field, value in (('training', 'yes'), ('counts', True), ('fold', 0), ('top_up', ['role'])):
                yield f'public {field}', lambda t, f=field, v=value: t[p][0].update({f: v})
            yield 'the parts swapped', lambda t: t.update({d: t[p], p: t[d]})
        for name, change in edits():
            w = self.world(lambda w: change(w.tables))
            with self.subTest(name=name):
                self.refuses('refused: ', self.labels, w)

    def test_the_label_file_must_fit_the_table(self):
        def edits():
            for part in ('discovery', 'public'):
                yield lambda its, p=part: its[p].pop()
                yield lambda its, p=part: its[p].append(copy.deepcopy(its[p][0]))
                yield lambda its, p=part: its[p][0].update(sentence=999)
                yield lambda its, p=part: its[p][0]['marks'].update({LIMITS: {'A': 'yes', 'B': 'no', 'soft': 0.0}})
                yield lambda its, p=part: its[p][0].update(marks={})
        for k, change in enumerate(edits()):
            w = self.world(lambda w: change(w.limits), decision=ADDED)
            with self.subTest(k=k):
                self.refuses('label-', self.labels, w)

    def test_a_locked_public_document_is_refused(self):
        w = self.world()
        self.refuses('locked', exp.load_labels, w.at, {w.tables['public'][0]['doc']})

    def test_a_public_document_of_test_half_stops_the_fit(self):
        def lock(w):
            path = w.data.mv40_dir / 'freeze.json'
            held = json.loads(path.read_text())
            held['test']['order'][3]['section'][0] = w.tables['public'][0]['doc']
            path.write_text(json.dumps(held))
        w = self.world(lock)
        self.refuses('locked', self.fit, w, 0)
        self.assertIn('locked', exp.ready(w.at)['labels'])

    def test_test_half_stops_before_any_text(self):
        w = self.world(test_doc_in_discovery=True)
        with mock.patch.object(mtm, '_read_sections', side_effect=AssertionError('text read')), \
                mock.patch.object(exp, 'load_labels', side_effect=AssertionError('labels read')):
            self.refuses('test_half', self.fit, w, 0)


class PublicGuard(Base):
    def test_public_rows_never_train(self):
        w = self.world(decision=ADDED)
        got = self.labels(w)
        public = {r['doc'] for r in got.public}
        self.fit(w, 1)
        seen = {d for e in self.engines for f in e.fits for d in f['docs']}
        self.assertTrue(seen and not seen & public)
        table = rows_of(w.at.out / 'fold-1/inputs/table.jsonl')
        self.assertFalse({r['doc'] for r in table} & public)
        sections = w.at.out / 'fold-1/inputs/sections.jsonl'
        self.assertEqual(sections.read_bytes(), (w.data.mv84_dir / 'sections_compat.jsonl').read_bytes())

    def test_each_guard_alone(self):
        w = self.world()
        got = self.labels(w)
        self.assertEqual(len(exp.training_rows(got)), len(got.discovery))
        for bad in (got.public[0], {**got.discovery[0], 'training': 'never'}, {**got.discovery[0], 'doc': got.public[0]['doc']},
                    {**got.discovery[0], 'counts': False}, {**got.discovery[0], 'use': 'top-up'},
                    {**got.discovery[0], 'top_up': ['role']}):
            with self.subTest(bad=bad):
                self.refuses('public', exp.training_rows, got._replace(discovery=[*got.discovery[:-1], bad]))
        sections, _ = mtm._read_sections(w.data.mv84_dir / 'sections_compat.jsonl')
        self.refuses('refused', mtm._read_table, w.at.mv134 / 'table-public.jsonl', sections, CLASSES, [*KEPT, OWN])


class Fit(Base):
    def test_the_plan_is_mv84s_with_the_new_labels(self):
        w = self.world(decision=ADDED)
        summary = self.fit(w, 2)
        self.assertEqual(summary['heads'], ['role', *KEPT, OWN, LIMITS])
        self.assertEqual(summary['seeds_trained'], [84001, 84002, 84003])
        self.assertEqual(summary['parity']['role_label_differences'], 0)
        plan, _ = mtm._planned(w.at.out / 'fold-2')
        base = t126.baseline_plan(w.data)
        self.assertEqual([(u['ids'], u['fold'], u['doc']) for u in plan.units], [(u['ids'], u['fold'], u['doc']) for u in base.units])
        self.assertEqual(plan.config, exp.recipe(base.config, [*KEPT, OWN, LIMITS]))
        self.assertEqual((plan.eval_mask, plan.marks), (base.eval_mask, [*KEPT, OWN, LIMITS]))
        got = {h: np.concatenate([u['targets']['shared'][h] for u in plan.units]) for h in plan.active_heads}
        for k, r in enumerate(w.tables['discovery']):  # one section a document, in the order of the table
            role = r['role']['soft'] or {}
            self.assertEqual(got['role'][k].tolist(), [role.get(c, 0.0) for c in CLASSES])
            for m, c in {**r['marks'], LIMITS: w.limits['discovery'][k]['marks'][LIMITS]}.items():
                yes = c['soft']
                self.assertEqual(got[m][k].tolist(), [0.0, 0.0] if yes is None else [1 - yes, yes], m)
        self.assertIn([0.5, 0.5], got[OWN].tolist())
        self.assertEqual(len(self.engines[-1].fits), 3)
        self.assertFalse({d for f in self.engines[-1].fits for d in f['docs']} & {u['doc'] for u in base.units if u['fold'] == 2})

    def test_check_plan_refuses_any_other_difference(self):
        w = self.world()
        self.fit(w, 0)
        base, labels = t126.baseline_plan(w.data), self.labels(w)

        def broken(edit):
            plan, _ = mtm._planned(w.at.out / 'fold-0')
            edit(plan)
            self.refuses('refused', exp.check_plan, plan, base, labels)
        broken(lambda p: p.units[0]['ids'].append(9))
        broken(lambda p: p.units[0].update(fold=4))
        broken(lambda p: p.units.pop())
        broken(lambda p: p.eval_mask.__setitem__(0, False))
        broken(lambda p: p.config['training'].update(epochs=12))
        broken(lambda p: p.config['heads']['loss_weights'].update(hedged=1.0))
        broken(lambda p: p.units[0]['targets']['shared']['hedged'].__setitem__((0, 1), 0.25))
        broken(lambda p: p.units[0]['targets']['shared']['role'].__setitem__((0,), 0.0))
        broken(lambda p: p.units[0]['targets']['shared'][OWN].__setitem__((slice(None),), 0.25))
        plan, _ = mtm._planned(w.at.out / 'fold-0')
        exp.check_plan(plan, base, labels)

    def test_a_scorer_that_reads_otherwise_stops_before_the_first_fit(self):
        w = self.world()
        roll = fx.FakeEngine.probabilities
        with mock.patch.object(fx.FakeEngine, 'probabilities', lambda self, net, units: {
                h: [np.roll(p, 1, axis=1) for p in x] for h, x in roll(self, net, units).items()}):
            self.refuses('like with like', self.fit, w, 0)
        self.assertFalse([f for e in self.engines for f in e.fits])

    def test_fit_checks_the_freeze_and_the_plan(self):
        w = self.world()
        (w.at.out / 'stray').write_text('x')
        with mock.patch.object(exp, 'load_labels', side_effect=AssertionError('labels read')):
            self.refuses('stray', self.fit, w, 0)
        (w.at.out / 'stray').unlink()
        real = exp.training_rows

        def altered(labels):
            rows = real(labels)
            at = next(i for i, r in enumerate(rows) if r['role']['soft'])
            return [{**r, 'role': cell('role', 'other', None)} if i == at else r for i, r in enumerate(rows)]
        with mock.patch.object(exp, 'training_rows', altered):
            self.refuses('targets of role', self.fit, w, 0)
        self.assertFalse([f for e in self.engines for f in e.fits])

    def test_resume_finish_and_bad_folds(self):
        w = self.world()
        with self.assertRaisesRegex(RuntimeError, 'bus'):
            self.fit(w, 4, crash_seed=84002)
        self.assertFalse((w.at.out / 'fold-4/fold_summary.json').exists())
        self.assertEqual(self.fit(w, 4)['seeds_trained'], [84001, 84002, 84003])
        self.assertEqual([f['seed'] for f in self.engines[-1].fits], [84002, 84003])
        self.refuses('finished', self.fit, w, 4)
        for bad in (5, -1, True, '1', None):
            self.refuses('fold', self.fit, w, bad)

    def test_stall_replacement_and_floor(self):
        w = self.world()
        got = self.fit(w, 0, stall_seeds=[84002])
        self.assertEqual(got['seeds_trained'], [84001, 84002, 84003, 84004])
        self.assertEqual({tuple(x) for x in got['selected_seeds'].values()}, {(84001, 84003, 84004)})
        self.refuses('non-stalled', self.fit, w, 1, stall_seeds=range(84001, 84007))
        self.refuses('floor', self.fit, w, 2, agree=False)
        self.assertEqual([p.name for p in sorted(w.at.out.glob('fold-*/fold_summary.json'))], ['fold_summary.json'])


class Readings(Offline):
    def test_role(self):
        for want, private, public in (
                ('better', (.001, .03), (-.019, .02)), ('no clear difference', (0., .03), (-.019, .02)),
                ('no clear difference', (.001, .03), (-.02, .02)), ('better', (1e-12, .03), (math.nextafter(-.02, 0), .02)),
                ('worse', (-.03, -1e-12), (.01, .02)), ('no clear difference', (-.03, 0.), (.01, .02)),
                ('worse', (.01, .02), (-.015, -1e-12)), ('no clear difference', (.01, .02), (-.03, 0.)),
                ('better', (.01, .02), (-.015, 0.)), ('no clear difference', (-.01, .01), (-.01, .01)),
                ('worse', (-.02, -.01), (-.02, -.01)), ('no clear difference', (-.005, .03), (.01, .05))):
            with self.subTest(private=private, public=public):
                self.assertEqual(exp.role_reading(private, public), want)

    def test_marks(self):
        def read(**change):
            m = {p: {k: [-.01, .01] for k in KEPT} for p in ('private', 'public')}
            for where, ends in change.items():
                part, mark = where.split('__')
                m[part][mark] = ends
            return exp.marks_reading(m)
        self.assertEqual(read(), 'safe')
        for where in (f'{p}__{m}' for p in ('private', 'public') for m in KEPT):
            for want, ends in (('harmed', [-.05, math.nextafter(-.02, -1)]), ('uncertain', [-.05, -.02]), ('uncertain', [-.02, .01]),
                               ('safe', [math.nextafter(-.02, 0), .01]), ('uncertain', [-.05, .04])):
                with self.subTest(where=where, ends=ends):
                    self.assertEqual(read(**{where: ends}), want)
        self.assertEqual(read(private__hedged=[-.05, .04], public__evaluative=[-.05, -.03]), 'harmed')

    def test_new_head(self):
        for want, kappa, ends in (('usable', .6, (.5, .7)), ('weak', math.nextafter(.6, 0), (.5, .7)),
                                  ('weak', .6, (math.nextafter(.5, 0), .7)), ('usable', .9, (.8, .95)), ('weak', .3, (.2, .4)),
                                  ('weak', .9, (.4, .95)), ('weak', -.1, (-.2, 0.))):
            with self.subTest(kappa=kappa, ends=ends):
                self.assertEqual(exp.head_reading(kappa, ends), want)

    def test_what_they_lead_to(self):
        for role, marks in itertools.product(('worse', 'better', 'no clear difference'), ('harmed', 'safe', 'uncertain')):
            want = 'planner_decides' if role == 'worse' or marks == 'harmed' else 'production_checkpoint'
            self.assertEqual(exp.leads_to(role, marks), want)
        for bad in (('bad', 'safe'), ('better', None), (None, 'harmed'), ('worse', 'bad')):
            self.refuses('refused', exp.leads_to, *bad)

    def test_fail_closed(self):
        good, marks = (-.01, .01), {p: {k: [-.01, .01] for k in KEPT} for p in ('private', 'public')}
        for bad in (None, NAN, INF, -INF, True, '0.1'):
            for ends in ((bad, .01), (-.01, bad)):
                self.refuses('refused', exp.role_reading, ends, good)
                self.refuses('refused', exp.role_reading, good, ends)
                self.refuses('refused', exp.head_reading, .7, ends)
                for part in marks:
                    m = copy.deepcopy(marks)
                    m[part]['evaluative'] = ends
                    self.refuses('refused', exp.marks_reading, m)
            self.refuses('refused', exp.head_reading, bad, (.5, .7))
        for ends in (None, (), (.1,), (.1, .2, .3), (.2, .1), 'ab'):
            self.refuses('refused', exp.role_reading, ends, good)
        for part, change in (('private', lambda m: m.pop('hedged')), ('public', lambda m: m.update(boosted=[-.01, .01]))):
            m = copy.deepcopy(marks)
            change(m[part])
            self.refuses('refused', exp.marks_reading, m)
        self.refuses('refused', exp.marks_reading, {'private': marks['private']})
        self.refuses('refused', exp.marks_reading, {})


# --- a small reference, written from the row and not from the module ---------------------------------------------------

def plain_kappa(truth, said):
    n, names = len(truth), set(truth) | set(said)
    same = sum(t == s for t, s in zip(truth, said)) / n
    chance = sum(truth.count(c) * said.count(c) for c in names) / n ** 2
    return (same - chance) / (1 - chance) if abs(1 - chance) > 1e-12 else float(same == 1)


def plain_interval(docs, figure, draws, seed):
    names, rng, got = sorted(set(docs)), np.random.default_rng(seed), []
    for _ in range(draws):
        picked = [names[k] for k in rng.integers(0, len(names), size=len(names))]
        got.append(figure([i for d in picked for i, x in enumerate(docs) if x == d]))
    return [float(np.quantile(got, q)) for q in (.025, .975)]


class Reference:
    """Both populations read again from the files alone."""

    def __init__(self, w, draws):
        self.draws = draws
        tables = {'private': w.tables['discovery'], 'public': w.tables['public']}
        limits = {'private': w.limits['discovery'], 'public': w.limits['public']}
        old = {'private': np.load(w.data.mv84_dir / 'predictions.npz'), 'public': np.load(w.data.ood_dir / 'mv84_predictions.npz')}
        new = np.load(w.at.out / 'score/predictions.npz')
        self.docs, self.truth, self.n, self.o = {}, {}, {}, {}
        for part, rows in tables.items():
            self.docs[part] = [r['doc'] for r in rows]
            for h in ('role', *KEPT, OWN, LIMITS):
                cells = [r['role'] if h == 'role' else limits[part][k]['marks'][h] if h == LIMITS else r['marks'][h]
                         for k, r in enumerate(rows)]
                names = CLASSES if h == 'role' else ['no', 'yes']
                self.truth[part, h] = [c['A'] if c['A'] == c['B'] and c['A'] in names else None for c in cells]
                axes = (0,) if part == 'private' else (0, 1)
                for side, held, key in ((self.n, new, f'{part}__{h}'), (self.o, old[part], f'shared__{h}')):
                    if key in held:
                        said = [names[k] for k in held[key].mean(axis=axes).argmax(1)]
                        side[part, h] = said[::-1] if w.reverse and part == 'private' else said

    def figures(self, part, h):
        keep = [i for i, t in enumerate(self.truth[part, h]) if t is not None]
        docs, truth, new = ([x[i] for i in keep] for x in (self.docs[part], self.truth[part, h], self.n[part, h]))

        def of(said):
            return lambda at: plain_kappa([truth[i] for i in at], [said[i] for i in at])
        every = range(len(keep))
        out = {'sentences': len(keep), 'new': of(new)(every), 'new_interval': plain_interval(docs, of(new), self.draws, exp.SEED)}
        if (part, h) in self.o:
            old = [self.o[part, h][i] for i in keep]

            def gap(at):
                return of(new)(at) - of(old)(at)
            out |= {'old': of(old)(every), 'difference': gap(every),
                    'difference_interval': plain_interval(docs, gap, self.draws, exp.SEED)}
        return out

    def readings(self):
        ends = {(p, h): self.figures(p, h)['difference_interval'] for p in ('private', 'public') for h in ('role', *KEPT)}
        (a_lo, a_hi), (b_lo, b_hi) = ends['private', 'role'], ends['public', 'role']
        its = [x for (_, h), x in ends.items() if h != 'role']
        role = 'worse' if a_hi < 0 or b_hi < 0 else 'better' if a_lo > 0 and b_lo > -.02 else 'no clear difference'
        marks = 'harmed' if any(hi < -.02 for _, hi in its) else 'safe' if all(lo > -.02 for lo, _ in its) else 'uncertain'
        heads = {}
        for h in (OWN, LIMITS):
            f = self.figures('private', h)
            heads[h] = 'usable' if f['new'] >= .6 and f['new_interval'][0] >= .5 else 'weak'
        return {'role': role, 'marks': marks, 'new_heads': heads,
                'leads_to': 'planner_decides' if role == 'worse' or marks == 'harmed' else 'production_checkpoint'}


class FullPass(Base):
    DRAWS = 25

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(exp, 'DRAWS', self.DRAWS)
        patch.start()
        self.addCleanup(patch.stop)

    def run_to_score(self, w, **engine):
        for k in range(5):
            self.fit(w, k, **engine)
        return self.score(w, **engine)

    def score(self, w, **engine):
        return exp.score(w.at, engine_factory=lambda plan, device=None: Engine(plan, **engine))

    def near(self, got, want):
        for key, x in want.items():
            with self.subTest(key=key):
                np.testing.assert_allclose(got[key], x, rtol=0, atol=1e-12)

    def test_against_the_reference_with_the_mark_added(self):
        w = self.world(decision=ADDED)
        meta = self.run_to_score(w)
        self.assertEqual((meta['models'], meta['parity']['role_label_differences']), (15, 0))
        with mock.patch.object(exp, 'role_reading', wraps=exp.role_reading) as rule:
            got = exp.evaluate(w.at)
        rule.assert_called_once_with(*(got['role'][p]['difference_interval'] for p in ('private', 'public')))  # (a), then (b)
        ref = Reference(w, self.DRAWS)
        for part in ('private', 'public'):
            self.near(got['role'][part], ref.figures(part, 'role'))
            for m in KEPT:
                self.near(got['marks'][part][m], ref.figures(part, m))
            for h in (OWN, LIMITS):
                self.near(got['new_heads'][h][part], ref.figures(part, h))
                self.assertNotIn('old', got['new_heads'][h][part])
        self.assertEqual(got['readings'], ref.readings())
        self.assertEqual(json.loads((w.at.out / 'results.json').read_text()), got)
        self.beside(w, got, ref)
        text = json.dumps(got)
        self.assertFalse([s for s in ('disc-', 'pub-', 'locked-', 'kettle', 'meadow') if s in text])
        self.refuses('exists', exp.evaluate, w.at)
        self.refuses('exists', self.score, w)
        self.assertTrue(exp.verify_freeze(w.at, allow_step2=True)['ok'])
        self.refuses('strictly', exp.verify_freeze, w.at)

    def beside(self, w, got, ref):
        for part, stored in (('private', w.stored['discovery']), ('public', w.stored['public'])):
            before = [r['role']['A'] if r['role']['A'] == r['role']['B'] else None for r in stored]
            truth, new, old = ref.truth[part, 'role'], ref.n[part, 'role'], ref.o[part, 'role']
            groups = {'changed': lambda b, t: b is not None and b != t, 'same': lambda b, t: b == t,
                      'newly_agreed': lambda b, t: b is None}
            for name, rule in groups.items():
                at = [i for i, (b, t) in enumerate(zip(before, truth)) if t is not None and rule(b, t)]
                r = got['beside']['role_by_change'][part][name]
                self.assertEqual(r['sentences'], len(at), (part, name))
                for side, said in (('new', new), ('old', old)):
                    share = r[f'{side}_right']
                    self.assertEqual(share, None) if not at else self.assertAlmostEqual(
                        share, sum(said[i] == truth[i] for i in at) / len(at))
            keep = [i for i, t in enumerate(truth) if t is not None]
            for role in ROLES:
                r = got['beside']['each_role'][part][role]
                one = [[int(x[i] == role) for i in keep] for x in (truth, new, old)]
                self.assertEqual(r['positives'], sum(one[0]))
                self.assertAlmostEqual(r['new'], plain_kappa(one[0], one[1]))
                self.assertAlmostEqual(r['old'], plain_kappa(one[0], one[2]))
        arxiv = [r['super_domain'] == 'stem_arxiv' for r in w.stored['public']]
        for name, want in (('arxiv', True), ('books', False)):
            for h in ('role', *KEPT, OWN, LIMITS):
                truth, new = ref.truth['public', h], ref.n['public', h]
                at = [i for i, t in enumerate(truth) if t is not None and arxiv[i] is want]
                r = got['beside']['by_source'][name][h]
                self.assertEqual(r['sentences'], len(at))
                self.assertAlmostEqual(r['new'], plain_kappa([truth[i] for i in at], [new[i] for i in at]))
        held = np.load(w.at.out / 'score/predictions.npz')
        stored = {'private': np.load(w.data.mv84_dir / 'predictions.npz'), 'public': np.load(w.data.ood_dir / 'mv84_predictions.npz')}
        folds = [r['fold'] for r in w.tables['discovery']]
        for part, h in itertools.product(('private', 'public'), ('role', 'hedged', OWN)):
            names, truth = CLASSES if h == 'role' else ['no', 'yes'], ref.truth[part, h]
            for side, probs in (('new', held[f'{part}__{h}']), ('old', stored[part][f'shared__{h}'] if h != OWN else None)):
                if probs is None:
                    self.assertNotIn(side, got['beside']['each_seed'][part][h])
                    continue
                for place in range(3):
                    p = probs[place] if part == 'private' else probs[:, place].mean(0)
                    at = [i for i, t in enumerate(truth) if t is not None]
                    self.assertAlmostEqual(got['beside']['each_seed'][part][h][side][place], plain_kappa(
                        [truth[i] for i in at], [names[k] for k in p[at].argmax(1)]))
                    for fold in range(5):
                        one = probs[place] if part == 'private' else probs[fold, place]
                        mine = [i for i in at if part == 'public' or folds[i] == fold]
                        self.assertAlmostEqual(got['beside']['each_model'][part][h][side][fold][place], plain_kappa(
                            [truth[i] for i in mine], [names[k] for k in one[mine].argmax(1)]))

    def test_each_sentence_is_predicted_by_the_models_that_never_saw_it(self):
        w = self.world()
        with mock.patch.object(exp, 'check_plan', wraps=exp.check_plan) as checks:
            self.run_to_score(w)
        self.assertEqual(checks.call_count, 10)  # once in each fit, once for each fold in the score
        base = t126.baseline_plan(w.data)
        units, index, _ = t126.public_units(w.data.ood_dir, base.config, None)
        with np.load(w.at.out / 'score/predictions.npz') as got:
            for fold in range(5):
                plan, _ = mtm._planned(w.at.out / f'fold-{fold}')
                engine = Engine(plan)
                for place, seed in enumerate((84001, 84002, 84003)):
                    net = {'seed': seed + 1000 * fold}
                    mine = [u for u in plan.units if u['fold'] == fold]
                    private, public = engine.probabilities(net, mine), engine.probabilities(net, units)
                    for h in plan.active_heads:
                        for u, p in zip(mine, private[h], strict=True):
                            np.testing.assert_array_equal(got[f'private__{h}'][place, slice(*u['span'])], p)
                        np.testing.assert_array_equal(got[f'public__{h}'][fold, place], np.concatenate(public[h])[index])

    def test_tampered_records_of_the_run_are_refused(self):
        w = self.world()
        for k in range(5):
            self.fit(w, k)
        self.tampered(w, 'fold-3/fold_summary.json', 'plan_sha256', 'another plan', self.score, w)
        self.score(w)
        self.tampered(w, 'score/score.json', 'public_keys_sha256', 'line up', exp.evaluate, w.at)
        self.tampered(w, 'score/score.json', 'freeze_sha256', 'another freeze', exp.evaluate, w.at)
        few = {'lo': 0.1, 'hi': 0.2, 'n_valid_draws': self.DRAWS - 1}
        with mock.patch.object(d116, '_cluster_bootstrap_ci', return_value=few):
            self.refuses('draws', exp.evaluate, w.at)
        self.assertFalse((w.at.out / 'results.json').exists())

    def tampered(self, w, name, key, words, f, *args):
        path = w.at.out / name
        good = path.read_bytes()
        path.write_text(json.dumps({**json.loads(good), key: '0' * 64}))
        self.refuses(words, f, *args)
        path.write_bytes(good)

    def test_a_table_in_another_order_than_the_plan(self):
        w = self.world(reverse=True, decision=ADDED)
        self.run_to_score(w)
        got, ref = exp.evaluate(w.at), Reference(w, self.DRAWS)
        self.near(got['role']['private'], ref.figures('private', 'role'))
        self.near(got['marks']['private']['hedged'], ref.figures('private', 'hedged'))
        self.near(got['new_heads'][OWN]['private'], ref.figures('private', OWN))

    def test_predictions_that_do_not_fit_are_refused(self):
        w = self.world()
        for k in range(5):
            self.fit(w, k)

        class Broken(Engine):
            def probabilities(self, net, units):
                out = super().probabilities(net, units)
                return {h: [p * np.nan for p in x] for h, x in out.items()} if net['seed'] == 87002 else out
        with self.assertRaisesRegex(SystemExit, 'non-finite'):
            exp.score(w.at, engine_factory=lambda plan, device=None: Broken(plan))
        self.assertFalse((w.at.out / 'score').exists())
        self.score(w)
        npz, meta = (w.at.out / 'score' / n for n in ('predictions.npz', 'score.json'))
        with np.load(npz) as held:
            good = {k: held[k] for k in held.files}
        for key, cut in (('private__role', np.s_[:, :, :8]), ('public__role', np.s_[:4]), ('public__hedged', np.s_[:, :, :-1]),
                         (f'private__{OWN}', np.s_[:2])):
            np.savez(npz, **{**good, key: good[key][cut]})
            meta.write_text(json.dumps({**json.loads(meta.read_text()), 'predictions_sha256': mtm._sha256_file(npz)}))
            with self.subTest(key=key):
                self.refuses('line up', exp.evaluate, w.at)

    def test_a_tie_is_read_as_mv84_and_ood01_read_it(self):
        tie = np.array([[.5, .5], [.6, .4], [.4, .6]])
        for part, want in (('private', [0, 0, 1]), ('public', [1, 0, 1])):
            self.assertEqual(exp._said(types.SimpleNamespace(part=part), 'hedged', tie).tolist(), want)
            self.assertEqual(exp._said(types.SimpleNamespace(part=part), 'role', tie).tolist(), [0, 0, 1])

    def test_dropped_and_not_measured(self):
        def no_own(w):
            for rows in w.tables.values():
                for r in rows:
                    del r['marks'][OWN]
        w = self.world(no_own)
        self.run_to_score(w)
        got = exp.evaluate(w.at)
        self.assertEqual((got['new_heads'], got['readings']['new_heads']), ({}, {}))
        self.assertEqual(got['labels']['not_measured'], [f'discovery/{OWN}', f'public/{OWN}'])
        self.assertEqual(got['labels']['heads'], ['role', *KEPT])

    def test_a_head_without_public_labels_is_read_on_private_text(self):
        def edit(w):
            for r in w.tables['public']:
                del r['marks'][OWN]
        w = self.world(edit)
        self.run_to_score(w)
        got = exp.evaluate(w.at)
        self.assertIsNone(got['new_heads'][OWN]['public'])
        self.assertIn(got['readings']['new_heads'][OWN], ('usable', 'weak'))

    def test_the_baseline_must_be_reproduced_first(self):
        w = self.world()
        self.run_to_score(w)
        real = mtm._load_json

        def shifted(where, gap):
            def load(path, name):
                obj = real(path, name)
                if name == where == 'mv84/results.json':
                    obj['heads']['role']['arms']['shared']['figure'] += gap
                if name == where == 'ood01/results.json':
                    obj['mv84_zero_shot']['marks']['evaluative']['kappa_050'] += gap
                return obj
            return mock.patch.object(mtm, '_load_json', load)
        for where in ('mv84/results.json', 'ood01/results.json'):
            with self.subTest(where=where), shifted(where, 2e-9), \
                    mock.patch.object(exp, 'reading', side_effect=AssertionError('read before the check')):
                self.refuses('reproduce', exp.evaluate, w.at)
        self.assertFalse((w.at.out / 'results.json').exists())
        with shifted('mv84/results.json', 5e-10):
            exp.evaluate(w.at)

    def test_what_changed_after_the_fits_is_refused(self):
        w = self.world()
        for k in range(4):
            self.fit(w, k)
        self.refuses('fold-4', self.score, w)
        self.refuses('score', exp.evaluate, w.at)
        w.tables['discovery'][0]['role'] = cell('role', ROLES[5], ROLES[6])
        held = (w.at.mv134 / 'table-discovery.jsonl').read_bytes()
        w.write()
        w.merge()
        self.fit(w, 4)
        self.refuses('other labels', self.score, w)
        (w.at.mv134 / 'table-discovery.jsonl').write_bytes(held)
        w.merge()
        self.refuses('other labels', self.score, w)
        shutil.rmtree(w.at.out / 'fold-4')
        self.fit(w, 4)
        weights = w.at.out / 'fold-2/fold-2/shared-s84003.safetensors'
        before = weights.read_bytes()
        weights.write_bytes(before + b' ')
        self.refuses('sha256', self.score, w)
        weights.write_bytes(before)
        self.score(w)
        w.write()
        w.merge()
        self.refuses('other labels', exp.evaluate, w.at)
        (w.at.mv134 / 'table-discovery.jsonl').write_bytes(held)
        w.merge()
        npz = w.at.out / 'score/predictions.npz'
        good = npz.read_bytes()
        npz.write_bytes(good + b' ')
        self.refuses('predictions.npz', exp.evaluate, w.at)
        npz.write_bytes(good)
        exp.evaluate(w.at)

    def test_one_class_gives_no_figure(self):
        docs = ['a', 'a', 'b', 'b']
        got = exp.reading(docs, np.array([0, 0, 0, 0]), np.array([0, 0, 0, 0]), 2)
        self.assertEqual((got['new'], got['new_interval'], got['sentences']), (None, None, 4))
        self.refuses('refused', exp.head_reading, got['new'], got['new_interval'])
        empty = exp.reading([], np.array([], int), np.array([], int), 2, np.array([], int))
        self.assertEqual((empty['sentences'], empty['new'], empty['difference']), (0, None, None))


class Step1(Base):
    def test_freeze_reads_bytes_only_and_is_repeatable(self):
        w = World(self.tmp / 'w')
        files = [p for x in exp.upstream(w.at).values() for p in x.values()]
        self.assertFalse([p for p in files if not Path(p).resolve().is_relative_to(self.tmp.resolve())])
        for p in files:
            Path(p).write_bytes(b'\xff\x00 unparseable ' + str(p).encode())
        real, mine = mtm._load_json, (w.at.out / 'freeze.json', w.at.record)

        def guarded(path, name):
            self.assertIn(Path(path), mine)
            return real(path, name)
        with mock.patch.object(np, 'load', side_effect=AssertionError('np.load')), \
                mock.patch.object(mtm, '_load_json', guarded), \
                mock.patch.object(d116, '_read_jsonl', side_effect=AssertionError('jsonl')), \
                mock.patch.object(exp, 'load_labels', side_effect=AssertionError('labels')), \
                mock.patch.object(mtm, 'build_plan', side_effect=AssertionError('plan')):
            exp.freeze(w.at)
            first = [p.read_bytes() for p in mine]
            exp.freeze(w.at)
            got = exp.verify_freeze(w.at)
        self.assertEqual([p.read_bytes() for p in mine], first)
        self.assertTrue(got['ok'])
        self.assertEqual([p.name for p in w.at.out.iterdir()], ['freeze.json'])
        held = json.loads(w.at.record.read_text())
        self.assertEqual((held['gpu_fits_run'], held['requests_sent'], held['step2_run']), (0, 0, False))
        self.assertEqual(held['freeze_sha256'], mtm._sha256_file(w.at.out / 'freeze.json'))
        (w.at.out / 'score').mkdir()
        self.refuses('refused', exp.freeze, w.at)

    def test_verify_refuses_every_changed_byte(self):
        w = self.world(merge=False)
        for group, files in exp.upstream(w.at).items():
            for name, path in files.items():
                path = Path(path).resolve()
                self.assertTrue(path.is_relative_to(self.tmp.resolve()))
                before = path.read_bytes()
                path.write_bytes(before + b' ')
                with self.subTest(file=f'{group}/{name}'):
                    self.refuses(re.escape(name), exp.verify_freeze, w.at)
                path.write_bytes(before)
        code = exp.code_hashes()
        for name in code:
            with mock.patch.object(exp, 'code_hashes', return_value={**code, name: '0' * 64}):
                self.refuses(re.escape(name), exp.verify_freeze, w.at)
        with mock.patch.dict(exp.SPEC, margin=0.03):
            self.refuses('refused', exp.verify_freeze, w.at)
        for path in (w.at.out / 'freeze.json', w.at.record):
            good = path.read_bytes()
            for old, new in ((b'"gpu_fits_run": 0', b'"gpu_fits_run": false'), (b'"margin": 0.02', b'"margin": 0.03')):
                self.assertIn(old, good)
                path.write_bytes(good.replace(old, new, 1))
                self.refuses('refused', exp.verify_freeze, w.at)
            path.write_bytes(good)
        (w.at.out / 'stray').write_text('x')
        self.refuses('strictly', exp.verify_freeze, w.at)
        self.refuses('stray', exp.verify_freeze, w.at, allow_step2=True)
        (w.at.out / 'stray').unlink()
        self.assertTrue(exp.verify_freeze(w.at)['ok'])

    def test_published_digests_are_enforced(self):
        w = self.world(merge=False, frozen=False)
        pins = exp.upstream_hashes(w.at)
        self.assertEqual({k: set(v) for k, v in exp.EXPECTED_SHA256.items()}, {k: set(v) for k, v in pins.items()})
        self.assertNotIn('ood05', pins)
        pins['ood01']['results.json'] = '0' * 64
        at = w.at._replace(data=t126.Inputs(**{**w.data.__dict__, 'expected_sha256': pins}))
        self.refuses('ood01/results.json', exp.upstream_hashes, at)
        self.assertEqual(exp.PRODUCTION.data.expected_sha256, exp.EXPECTED_SHA256)
        for k, v in exp.EXPECTED_SHA256.items():
            if k != 'mv134_record':
                self.assertEqual(v, t126.EXPECTED_SHA256[k])
        self.assertEqual(exp.EXPECTED_SHA256['mv134_record'],
                         {'d159_relabel.json': mtm._sha256_file(REPO / 'experiments/preregistration/d159_relabel.json')})

    def test_no_running_file_is_missing_from_the_pins(self):
        self.assertEqual(sorted(exp.code_hashes()), fx.imported_files(REPO, 'experiments.d159_mv135_retrain'))
        self.assertIn('experiments/d159_mv135_retrain.py', exp.code_hashes())

        def module(file):
            m = types.ModuleType('m')
            m.__file__ = str(file)
            return m
        env = REPO / '.venv'
        loaded = {'a': module(REPO / 'experiments/move_tagger_multi.py'), 'b': module('_ops.py'),
                  'c': module(env / 'lib/python3/site-packages/json.py')}
        with mock.patch.object(exp, 'sys', types.SimpleNamespace(modules=loaded, prefix=str(env), exec_prefix=str(env))):
            exp.check_modules()
            loaded['d'] = module(REPO / 'experiments/runner.py')
            self.refuses('experiments/runner.py', exp.check_modules)

    def test_commands(self):
        commands = exp.step2_commands()
        self.assertEqual(list(commands), ['ready', 'verify_freeze', *(f'fit_fold_{k}' for k in range(5)), 'score', 'evaluate'])
        self.assertTrue(commands.pop('ready').startswith('git fetch -q origin main && '))
        for name, text in commands.items():
            with self.subTest(name=name):
                subprocess.run(['bash', '-n', '-c', text], check=True)
                claims = re.findall(r' -c (\S+)', text)
                self.assertTrue(claims and all(fx.CLAIM_RE.match(c) for c in claims), claims)
                self.assertNotIn('#', text)
                cpus = [c.split(':')[1] for c in claims if c.startswith('cpu:')]
                self.assertEqual(len(cpus), 1)
                for cap in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                    self.assertIn(f'{cap}={cpus[0]} ', text)
                self.assertIn('-n "embed-write MV-135 ', text)
                gpu = name.startswith('fit') or name == 'score'
                self.assertEqual('gpu.3090:1' in claims, gpu)
                self.assertEqual('HF_HUB_OFFLINE=1' in text, gpu)
                self.assertIn('/work/embed-write-train/venv/bin/python' if gpu else '/work/embed-write/.venv/bin/python', text)
                self.assertIn('LLAMASWAP_URL=http://127.0.0.1:9 ', text)

    def test_the_record_holds_the_commands_the_pins_and_the_rules(self):
        record = (REPO / 'docs/discovery/mv135-retrain-r313.md').read_text(encoding='utf-8')
        held = json.loads((REPO / 'experiments/preregistration/d159_mv135_retrain.json').read_text(encoding='utf-8'))
        for text in (*held['step2_commands'].values(), held['freeze_sha256'], exp.TABLE_RECORD, exp.LABEL_RECORD,
                     mtm._sha256_file(REPO / 'experiments/preregistration/d159_mv135_retrain.json')):
            self.assertIn(text, record)
        self.assertEqual(held['step2_commands'], exp.step2_commands())

    def test_detectable_follows_from_the_published_intervals(self):
        got = exp.detectable()
        role = got['role']
        self.assertAlmostEqual(role['private']['half_width'], (.0015 + .0138) / 2, places=4)
        self.assertAlmostEqual(role['public']['half_width'], (.0245 + .0217) / 2, places=4)
        self.assertAlmostEqual(role['public']['detectable_at_80_percent_power'], (.0245 + .0217) / 3.92 * 2.8016, places=3)
        mark = got['marks']['comparative_or_contrastive']
        self.assertAlmostEqual(mark['private']['half_width'], (.0786 + .0021) / 2, places=4)
        self.assertFalse(mark['private']['could_read_safe_without_a_change'])
        self.assertTrue(got['marks']['evaluative']['private']['could_read_safe_without_a_change'])


if __name__ == '__main__':
    unittest.main()
