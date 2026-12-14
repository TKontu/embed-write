"""MV-51 on invented documents, planted labels and a loopback reader; no request leaves this machine, and no real
``gq`` is asked."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_reports as mr
from experiments import move_short as t
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from tests.test_move_reports import GLIMMER, INVENTORY, MINE, MOVES, OTHER_C0, section, status
from tests.test_zone_reader_local import FakeServer, models, running_many


def rows_of(docs, label, loads=(1, 1, 2)):
    """``docs``: {document: sections of 3 sentences}; ``label(pass, sentence number)`` the label."""
    rows = []
    for doc, n in docs.items():
        for i in range(n):
            for k in range(3):
                at = len(rows)
                rows.append(dict(section=(doc, f's{i}'), doc=doc, kind='short', pos=k, size=3,
                                 loads=dict(zip(t.PASSES, loads)), **{p: label(p, at) for p in t.PASSES}))
    return rows


def steady(p, at):
    return MOVES[at % 3]


def off(which, every):
    return lambda p, at: MOVES[(at + (p == which and at % every == 0)) % 3]


DOCS = dict(a=100) | {d: 20 for d in 'bcdefghi'}


class PopulationTests(unittest.TestCase):
    def test_only_very_short_sections_no_row_holds_outside_every_test_document(self):
        sections = {(doc, f's{i}'): section(n, 1, index=9 - i) for doc in ('da', 'db', 'dc', 'dd')
                    for i, n in enumerate((4, 1, 5, 3))}
        got = t.unread(sections, spent={('da', 's0')}, reports={('dc', 's1'), ('dc', 's2')},
                       orders=dict(discovery={('da', 's2'), ('dd', 's3')}, test={('db', 's2')}))
        self.assertEqual(got, [('da', 's3'), ('da', 's1'), ('dc', 's3'), ('dc', 's0'), ('dd', 's1'), ('dd', 's0')])


class ReadingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(t._own, 'DRAWS', 300))

    def test_every_reading_in_order_from_planted_labels(self):
        gone = lambda p, at: None if p == 'L1' and at % 6 == 0 else steady(p, at)
        both = lambda p, at: None if p == 'L1' and at % 6 == 0 else off('L3', 4)(p, at)
        third = lambda p, at: None if p == 'L3' and at % 6 == 0 else steady(p, at)
        for label, number in ((gone, 1), (both, 1), (steady, 2), (off('L3', 50), 2), (off('L3', 4), 3),
                              (off('L3', 10), 4), (third, 4)):
            got = t.summarize(rows_of(DOCS, label))
            with self.subTest(number=number):
                self.assertEqual((got['number'], got['reading'], got['leads_to']),
                                 (number, t.READINGS[number - 1], t.LEADS_TO[number - 1]))
                self.assertEqual(got['qualifier'], t.QUALIFIER)

    def test_the_largest_document_alone_settles_nothing(self):
        only_large = lambda p, at: MOVES[(at + (p == 'L3' and at >= 300 and at % 4 == 0)) % 3]
        self.assertEqual(t.summarize(rows_of(DOCS | dict(a=100), only_large))['number'], 4)
        unanswered = lambda p, at: None if p == 'L1' and at >= 300 and at % 8 == 0 else steady(p, at)
        got = t.summarize(rows_of(DOCS, unanswered))
        self.assertLess(got['sets']['all']['unanswered']['L1'], .10)
        self.assertEqual(got['number'], 1)  # 0.125 of the sentences outside the largest document

    def test_bars_are_strict(self):
        of = lambda low, high, entering=1., unanswered=0.: dict(
            unanswered=dict(L1=unanswered), S={'of all sentences': entering, 'figure': .9, 'interval': [low, high]})
        good = of(.95, .99)
        for x, number in ((good, 2), (of(.9, .99), 4), (of(.5, .9), 4), (of(.95, .99, .9), 2), (of(.95, .99, .89), 4),
                          (of(.95, .99, 1., .1), 2), (of(.95, .99, 1., .11), 1), (of(None, None), 4)):
            self.assertEqual(t.decide(dict(all=x, rest=good)), number)
            self.assertEqual(t.decide(dict(all=good, rest=x)), number)
        self.assertEqual(t.decide(dict(all=of(.5, .6), rest=of(.5, .6))), 3)
        self.assertEqual(t.decide(dict(all=of(.5, .6), rest=good)), 4)

    def test_figures_by_hand_with_the_loads_parted(self):
        rows = rows_of(DOCS, lambda p, at: MOVES[(at + (p == 'L3' and at % 7 == 0) + (p == 'L2' and at % 11 == 0)) % 3])
        for r in rows[:9]:
            r['loads'] = dict(L1=1, L2=2, L3=2)  # pass 2 went on in a new load here
        for r in rows[9:12]:
            r['loads'] = dict(L1=2, L2=2, L3=2)  # no reload between the passes
        got = t.summarize(rows)['sets']
        for name, use in (('all', rows), ('rest', [r for r in rows if r['doc'] != 'a'])):
            apart = [r for r in use if r['loads']['L1'] != r['loads']['L3']]
            once = [r for r in use if r['loads']['L1'] == r['loads']['L2']]
            s, one = np.mean([r['L1'] == r['L3'] for r in apart]), np.mean([r['L1'] == r['L2'] for r in once])
            self.assertEqual(got[name]['S']['sentences'], len(apart))
            self.assertAlmostEqual(got[name]['S']['of all sentences'], len(apart) / len(use))
            self.assertAlmostEqual(got[name]['S']['figure'], s)
            self.assertAlmostEqual(got[name]['the same label in one load']['figure'], one)
            self.assertAlmostEqual(got[name]['S minus that share']['figure'], s - one)


class StageTests(unittest.TestCase):
    """The real freeze, sending and reading code on files, a loopback endpoint and invented ``gq status`` text."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/mv51', self.root/'move_short.json'
        self.sections, self.views = {}, {}
        for doc in ('da', 'db', 'dc', 'dt'):
            for i, n in enumerate((4, 1, 6, 2)):
                text = [f'Kettle {doc} {i} thing {k}.' for k in range(n)]
                self.sections[doc, f's{i}'] = section(n, 1, index=i)
                self.views[doc, f's{i}'] = dict(heading='Glazes', paragraphs=[dict(text=' '.join(text), frame=text)])
        paths = {k: self.root/k for k in ('frame.jsonl', 'inventory')}
        paths['frame.jsonl'].write_text('{}')
        paths['inventory'].write_text(json.dumps(INVENTORY))
        rec = {'inputs': {k: dict(path=str(p), sha256=mz.ec.sha256(p)) for k, p in paths.items()}}
        order = lambda *keys: dict(drawn=1, order=[dict(section=list(k), start=0, end=6) for k in keys])
        self.held = {'zones2-r313': {}, 'mv37-r313': dict(sections=[dict(section=['dc', 's1'])]),
                     'mv40-r313': dict(discovery=order(('da', 's2'), ('db', 's2')), test=order(('dt', 's2')))}
        for name, value in self.held.items():
            (self.root/'moves'/name).mkdir(parents=True)
            (self.root/'moves'/name/'freeze.json').write_text(json.dumps(value))
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        patch(t.mz, '_stage_setup', return_value=(rec, dict(record_sha256='fixture'), self.sections, paths))
        patch(t.mz, 'section_views', side_effect=lambda root, record, s, keys: {k: self.views[k] for k in keys})
        patch(t.ol, 'earlier', return_value=({('db', 's3')}, dict(old='x')))
        patch(t, 'SOURCES', {name: mz.ec.sha256(self.root/'moves'/name/'freeze.json')
                             for name in ('mv37-r313', 'mv40-r313')})
        patch(t, 'POPULATION', dict(unread=dict(sections=7, sentences=18, documents=3),
                                    largest=dict(sections=3, sentences=7),
                                    by_size={'1': 2, '2': 2, '3': 0, '4': 3}))
        patch(t._own, 'JOBS', dict.fromkeys(t.PASSES, 7))
        self.merged = patch(t._own.ml.ms, 'on_main', return_value=True)
        self.read42 = patch(t, 'mv42_is_read', return_value=True)
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='aaaaaaaa01'))
        self.leases = [MINE]
        patch(t._own, '_gq_status', side_effect=lambda: status(*self.leases))
        self.server = self.enterContext(FakeServer())
        patch(t._own.mt, 'BASE', self.server.base)
        self.card, self.script = [(GLIMMER, 'ready')], []
        self.server.route('GET', '/v1/models', models(mt.ALIAS, GLIMMER, OTHER_C0))
        self.server.route('GET', '/running', lambda srv, req: running_many(*self.card)(srv, req))
        self.server.route('POST', '/v1/chat/completions', self.answer)

    def answer(self, srv, req):
        got = self.script.pop(0) if self.script else None
        if isinstance(got, int):
            return got, {}, {}
        self.card = [(mt.ALIAS, 'ready')]
        asked = re.findall(r'^(\d+)\. SENTENCE: Kettle \w+ (\d+) thing (\d+)\.$',
                           req['body']['messages'][0]['content'], re.M)
        text = '\n'.join(f'{n}: {MOVES[(int(i) + int(k)) % 3]}' for n, i, k in asked) if got is None else got
        return 200, {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}, {}

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='move_short', alias=mt.ALIAS, opt_in='MV-51 under D-085; D-019 not used', confirmed_by='fixture',
            threshold='test', metric='test', confirmed_at='2026-12-14T00:00:00Z',
            freeze_sha256=mz.ec.sha256(self.out/'freeze.json'), module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, stage):
        return t.run(stage, self.root, self.out, self.root)

    def journal(self, *arms):
        path = self.out/'requests-local.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if not arms or r['arm'] in arms]

    def test_freeze_holds_the_plan_no_text_and_sends_nothing_and_rebuilds_equal(self):
        frozen = self.prepare()
        self.assertEqual((frozen['row'], frozen['population']), ('MV-51', t.POPULATION))
        self.assertEqual([tuple(s['section']) for s in frozen['sections']],
                         [('da', 's0'), ('da', 's1'), ('da', 's3'), ('db', 's0'), ('db', 's1'), ('dc', 's0'),
                          ('dc', 's3')])
        self.assertEqual(frozen['jobs'], dict(smoke_L=1, L1=7, L2=7, L3=7))
        self.assertEqual(len({frozen['prompts_sha256'][p] for p in t.PASSES}), 1)
        self.assertNotIn('Kettle', (self.out/'freeze.json').read_text())
        self.assertEqual(t._build(self.root).snapshot, json.loads((self.out/'freeze.json').read_text()))
        self.assertFalse(self.server.srv.requests)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)

    def test_freeze_stops_on_other_counts_or_another_source(self):
        with mock.patch.object(t, 'POPULATION', t.POPULATION | dict(largest=dict(sections=3, sentences=8))), \
                self.assertRaisesRegex(SystemExit, 'counts'):
            t.freeze(self.root, self.out)
        (self.root/'moves/mv40-r313/freeze.json').write_text(json.dumps(self.held['mv40-r313']) + ' ')
        with self.assertRaisesRegex(SystemExit, 'mv40-r313'):
            t.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_every_later_stage_refuses_until_the_record_is_on_main_and_fits(self):
        self.prepare()
        for stage in ('smoke local', 'local 1', 'local 3', 'read'):
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(stage)
            self.merged.return_value = True
            for wrong in (dict(freeze_sha256='x'), dict(module_sha256='x'), dict(confirmed_by='')):
                self.confirm(**wrong)
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
        self.assertFalse(self.server.srv.requests)

    def test_the_run_a_killed_job_and_the_one_read(self):
        self.prepare()
        self.stage('smoke local')
        with self.assertRaisesRegex(SystemExit, 'new load'):
            self.stage('local 1')  # the smoke's model is still loaded
        self.card, real = [], t._own._Local.ask
        calls = []

        def killed(reader, arm, prompt):
            calls.append(arm)
            if len(calls) == 4:
                raise KeyboardInterrupt
            return real(reader, arm, prompt)
        with mock.patch.object(t._own._Local, 'ask', killed), self.assertRaises(KeyboardInterrupt):
            self.stage('local 1')
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('local 3')
        self.assertTrue(self.stage('local 1')['complete'])
        sent = [e['job'] for e in self.journal('L1') if e['event'] == 'sent']
        self.assertEqual(sent, [0, 1, 2, 3, 3, 4, 5, 6])  # only the request without a reply goes again
        with self.assertRaisesRegex(SystemExit, 'new load'):
            self.stage('local 3')
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read')
        self.card = []
        self.assertTrue(self.stage('local 3')['complete'])
        before = len(self.server.chats)
        self.assertTrue(self.stage('local 3')['complete'])
        self.assertEqual(len(self.server.chats), before)
        self.read42.return_value = False
        with self.assertRaisesRegex(SystemExit, 'MV-42'):
            self.stage('read')
        self.assertFalse((self.out/'results.json').exists())
        self.read42.return_value = True
        got = self.stage('read')
        self.assertEqual((got['row'], got['number'], got['loads']),
                         ('MV-51', 2, dict(smoke_L=[1], L1=[2], L2=[2], L3=[3])))
        self.assertEqual(got['sets']['all']['S']['sentences'], 18)
        self.assertNotIn('"da"', (self.out/'results.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_the_card_rule_of_d103_is_the_modules_own(self):
        self.prepare()
        for card, leases in (([('both-cards', 'ready')], []), ([('qwen3.8-27b-split', 'ready')], []),
                             ([('b1.other', 'ready')], []),
                             ([(OTHER_C0, 'ready')], [('bbbbbbbb02', 'queued', f'llm={OTHER_C0}')]),
                             ([], [('bbbbbbbb02', 'queued', f'llm={mt.ALIAS}')])):
            self.card, self.leases = card, [MINE, *leases]
            with self.subTest(card=card), self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('smoke local')
        self.assertFalse(self.server.chats)
        self.card, self.leases = [('a2.mineru', 'ready')], [MINE, ('bbbbbbbb02', 'granted', 'llm=a2.mineru')]
        self.assertTrue(self.stage('smoke local')['complete'])


class ModuleTests(unittest.TestCase):
    def test_the_pinned_modules_keep_their_settings(self):
        self.assertEqual((mr.GATE, mr.JOBS['L1'], mr.CAPS['local'], set(mr.CLOUD)),
                         ('move_reports', 879, 3300, {'M', 'D'}))
        self.assertIsNone(mt.LOCAL.card_of('a2.mineru'))
        self.assertEqual((t._own.mt.LOCAL.MAX_TOKENS, t._own.mt.LOCAL.TIMEOUT), (mt.LOCAL.MAX_TOKENS, mt.LOCAL.TIMEOUT))

    def test_the_cap_that_stops_the_run_is_the_frozen_one(self):
        self.assertEqual(t._own.CAPS, dict(local=t.CAP))

    def test_mv42_is_read_once_its_row_is_ticked_on_main(self):
        for text, want in (('- [x] **MV-42** `[A]` Which', True), ('- [ ] **MV-42** `[A]` Which', False),
                           ('- [~] **MV-42** `[A]`', False), ('see - [x] **MV-42**', False), ('', False)):
            got = mock.Mock(returncode=0, stdout=f'one\n{text}\ntwo')
            with mock.patch.object(t.subprocess, 'run', return_value=got):
                self.assertIs(t.mv42_is_read(), want)
        with mock.patch.object(t.subprocess, 'run', return_value=mock.Mock(returncode=128, stdout='')):
            self.assertFalse(t.mv42_is_read())

    def test_command_line(self):
        for argv, stage in ((['smoke'], 'smoke local'), (['local', '1'], 'local 1'), (['local', '3'], 'local 3')):
            with mock.patch.object(t, 'run', return_value=dict(complete=False)) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(t.main(argv), 2)
            self.assertEqual(run.call_args.args[0], stage)
        for argv in ([], ['cloud'], ['local', '2']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(argv)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_and_the_rule_in_the_rows_words(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'strong-model review', "planner's merge", 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertEqual((record['alias'], record['lease_claim']), (mt.ALIAS, f'llm={mt.ALIAS}'))
        row = (Path(t.__file__).parents[1]/'docs/todo-09-corpus.md').read_text()
        for text in (*t.READINGS, *t.LEADS_TO, t.QUALIFIER):
            self.assertIn(text, record['threshold'] + record['consequences'])
        for field in ('population', 'passes', 'metric', 'threshold', 'consequences', 'limits', 'caps_and_card'):
            self.assertIn(record[field], row, field)
        self.assertEqual((record['counts'], record['jobs'], record['cap'], record['seed'], record['draws']),
                         (t.POPULATION, t._own.JOBS, t.CAP, t.SEED, t._own.DRAWS))


if __name__ == '__main__':
    unittest.main()
