"""MV-32 on invented sections, planted labels and a loopback reader; no request leaves this machine."""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_line as ml
from experiments import move_local as t
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import trial_provider as tp
from tests.test_zone_reader_local import FakeServer, models, running, running_many

NAN = float('nan')
GLIMMER = 'c0.muse-glimmer'
MOVES = ('report', 'describe', 'conclude')
INVENTORY = dict(moves=[dict(name=m, definition=f'Old {m}.', **{'not': f'Not {m}.'}) for m in mw.MOVES],
                 other='Anything else.', procedure=['Is it so? Then report.'])


def rows_of(sizes, label, reread=()):
    """Invented rows: ``sizes`` holds (document, sentences), one section each; ``label(reader, i, k)`` the labels."""
    rows = []
    for i, (doc, n) in enumerate(sizes):
        for k in range(n):
            row = dict(section=(doc, f's{i}'), doc=doc, pos=k, **{r: label(r, i, k) for r in 'LMD'})
            rows.append(row | (dict(R=label('R', i, k)) if i in reread else {}))
    return rows


def steady(r, i, k):
    return MOVES[(i + k) % 3]


def off(reader, every):
    """That reader gives another move to every ``every``-th sentence."""
    return lambda r, i, k: MOVES[(i + k + (r == reader and k % every == 0)) % 3]


class FigureTests(unittest.TestCase):
    sizes = [('z', 7), ('a', 12), ('m', 9), ('a', 4)]

    def noisy(self, r, i, k):
        return MOVES[(i + k + (r == 'L' and k % 4 == 0) + (r == 'M' and k % 5 == 1) + (r == 'D' and i * k % 3 == 1)) % 3]

    def test_one_matrix_of_whole_documents_for_the_four_figures(self):
        rows = rows_of(self.sizes, self.noisy)
        rows[0]['L'] = rows[9]['M'] = rows[20]['D'] = None
        got = t.figures(rows)
        use = [r for r in rows if None not in (r['L'], r['M'], r['D'])]
        docs = ['a', 'm', 'z']
        samples = {f: [] for f in ('LM', 'LD', 'MD', 'G')}
        for one in np.random.default_rng(32001).integers(0, 3, size=(2000, 3)):
            # A document drawn twice stands in the resample twice, with every one of its sentences.
            drawn = [r for j in one for r in use if r['doc'] == docs[j]]
            k = {p: mi.kappa([r[p[0]] for r in drawn], [r[p[1]] for r in drawn]) for p in ('LM', 'LD', 'MD')}
            for name, value in (k | dict(G=(k['LM'] + k['LD']) / 2 - k['MD'])).items():
                samples[name].append(value)
        self.assertEqual((got['sentences'], got['documents']), (len(use), 3))
        for name, values in samples.items():
            np.testing.assert_allclose(got[name]['interval'], np.quantile(values, [.025, .975]), atol=1e-12)
            self.assertEqual(got[name]['left_out'], 0)
        point = {p: mi.kappa([r[p[0]] for r in use], [r[p[1]] for r in use]) for p in ('LM', 'LD', 'MD')}
        self.assertAlmostEqual(got['G']['figure'], (point['LM'] + point['LD']) / 2 - point['MD'], 12)
        self.assertEqual({p: got[p]['figure'] for p in point}, point)

    def test_a_resample_that_is_not_a_number_is_left_out_and_counted(self):
        rows = rows_of([('a', 6), ('b', 4)], lambda r, i, k: 'report' if i else steady(r, i, k))
        only_b = int((np.random.default_rng(32001).integers(0, 2, size=(2000, 2)) == 1).all(axis=1).sum())
        got = t.figures(rows)
        self.assertGreater(only_b, 0)
        self.assertEqual([got[f]['left_out'] for f in ('LM', 'LD', 'MD', 'G')], [only_b] * 4)
        empty = t.figures([])
        self.assertEqual((empty['G']['figure'], empty['G']['interval'], empty['G']['left_out']), (None, [None] * 2, 2000))


def figs(lm=(.5, .7), ld=(.5, .7), g=(-.1, .1), points=(.6, .6, 0.)):
    return {name: dict(figure=p, interval=list(ends)) for name, p, ends in zip(('LM', 'LD', 'G'), points, (lm, ld, g))}


class ReadingTests(unittest.TestCase):
    def test_every_bar_and_reading_in_order(self):
        above, below = (lambda x: math.nextafter(x, 9)), (lambda x: math.nextafter(x, -9))
        low, gone = (below(.4) - .2, below(.4)), (-.3, below(-.15))
        cases = [(above(.1), figs(), 1), (above(.1), figs(lm=low), 1), (.1, figs(), 2),
                 (0, figs(lm=(above(.4), .7), ld=(above(.4), .7), g=(above(-.15), .1)), 2),
                 (0, figs(lm=(.4, .7)), 4), (0, figs(ld=(.4, .7)), 4), (0, figs(g=(-.15, .1)), 4),
                 (0, figs(lm=low), 3), (0, figs(ld=low), 3), (0, figs(g=gone), 3),
                 (0, figs(lm=(.2, .4)), 4), (0, figs(ld=(.2, .4)), 4), (0, figs(g=(-.3, -.15)), 4)]
        for unanswered, figures, number in cases:
            with self.subTest(unanswered=unanswered, figures=figures):
                self.assertEqual(t.decide(unanswered, figures), number)

    def test_not_a_number_meets_no_bar(self):
        for x in (None, NAN):
            self.assertEqual(t.decide(0, figs((x, x), (x, x), (x, x), (x, x, x))), 4)
            self.assertEqual(t.decide(0, figs(lm=(x, x))), 4)
            self.assertEqual(t.decide(0, figs(points=(.6, .6, x))), 4)
            self.assertEqual(t.decide(0, figs(g=(-.4, -.3), points=(.6, .6, x))), 4)

    def test_readings_from_planted_labels_in_the_rows_words(self):
        sizes = [(d, 12) for d in 'abcdefghij']

        def mixed(r, i, k):
            """L agrees with the others in half of the documents only."""
            return MOVES[(i + k + (r == 'L' and i % 2 and k % 2)) % 3]
        cases = [(lambda r, i, k: None if r == 'L' and k < 2 else steady(r, i, k), 1), (steady, 2),
                 (off('L', 12), 2), (lambda r, i, k: MOVES[k // 3 % 3] if r == 'L' else steady(r, i, k), 3),
                 (off('L', 3), 3),  # both kappas above 0.40, the gap beyond 0.15
                 (mixed, 4)]
        for label, number in cases:
            got = t.summarize(rows_of(sizes, label, reread=range(10)), {}, [], 100)
            with self.subTest(number=number):
                self.assertEqual((got['number'], got['reading']), (number, t.READINGS[number - 1]))
                self.assertEqual(got['leads_to'], t.LEADS_TO[number - 1])
                self.assertEqual(got['qualifier'], 'on labels of three language models, 76 sections of 22 documents, '
                                                   'no expert or operator judgment')
                json.dumps(got, allow_nan=False)
        gap = t.summarize(rows_of(sizes, off('L', 3)), {}, [], 100)['figures']
        self.assertGreater(gap['LM']['interval'][0], .4)
        self.assertEqual(t.READINGS, (
            'the local reader does not answer steadily', 'the local reader holds on sections it had not read',
            'the local reader does not hold on sections it had not read', 'cannot tell at this size'))

    def test_the_unanswered_share_is_over_every_sentence_of_pass_one(self):
        rows = rows_of([('a', 10), ('b', 10)], lambda r, i, k: None if (r, i, k) in (('L', 0, 0), ('R', 0, 1))
                       else steady(r, i, k), reread=(0,))
        self.assertEqual(t.summarize(rows, {}, [], 100)['unanswered_share'], 1 / 20)


class BesideTests(unittest.TestCase):
    sizes = [('b', 6), ('a', 6), ('a', 6), ('c', 6)]

    def test_the_reread_rests_on_sentences_answered_twice_with_its_own_matrix(self):
        rows = rows_of(self.sizes, off('R', 4), reread=(0, 1, 3))
        rows[0]['L'] = rows[7]['R'] = None
        got = t.reread(rows)
        use = [r for r in rows if 'R' in r and None not in (r['L'], r['R'])]
        self.assertEqual((got['sentences'], got['documents']), (16, 3))
        self.assertEqual(got['kappa']['figure'], mi.kappa([r['L'] for r in use], [r['R'] for r in use]))
        self.assertEqual(got['same_move']['figure'], sum(r['L'] == r['R'] for r in use) / 16)
        kappas, same = [], []
        for one in np.random.default_rng(32001).integers(0, 3, size=(2000, 3)):
            drawn = [r for j in one for r in use if r['doc'] == 'abc'[j]]
            kappas.append(mi.kappa([r['L'] for r in drawn], [r['R'] for r in drawn]))
            same.append(np.mean([r['L'] == r['R'] for r in drawn]))
        np.testing.assert_allclose(got['kappa']['interval'], np.quantile(kappas, [.025, .975]), atol=1e-12)
        np.testing.assert_allclose(got['same_move']['interval'], np.quantile(same, [.025, .975]), atol=1e-12)

    def test_sections_split_by_whether_all_their_requests_went_out_in_one_start(self):
        rows = rows_of(self.sizes, off('R', 4), reread=(0, 1, 3))
        b, a, c = (('b', 's0'), ('a', 's1'), ('c', 's3'))
        starts = {b: {1}, a: {1, 2}, c: {2}, ('a', 's2'): {1}}
        got = t.summarize(rows, starts, [], 100)['beside']['reread']
        self.assertEqual((got['all']['sentences'], got['same start']['sentences'], got['different starts']['sentences']),
                         (18, 12, 6))
        want = t.reread([r for r in rows if r['section'] in (b, c)])
        self.assertEqual({k: got['same start'][k] for k in want}, want)
        with_d = got['beside the cloud reader D']
        self.assertEqual(with_d['sentences'], 18)
        both = [r for r in rows if 'R' in r]
        self.assertEqual(with_d['kappa_LD'], mi.kappa([r['L'] for r in both], [r['D'] for r in both]))

    def test_a_group_without_sentences_or_without_a_number_says_so(self):
        rows = rows_of([('a', 4), ('b', 4)], lambda *_: 'report', reread=(0, 1))
        got = t.summarize(rows, {('a', 's0'): {1}, ('b', 's1'): {1}}, [], 100)['beside']['reread']
        self.assertEqual(got['different starts']['note'], 'no sentence')
        self.assertEqual(got['same start']['note'], 'kappa is not a number')
        self.assertIsNone(got['same start']['kappa']['figure'])
        self.assertEqual(got['same start']['same_move']['figure'], 1)
        self.assertNotIn('note', t.reread(rows_of(self.sizes, steady, reread=(0, 1))))

    def test_per_move_confusion_and_the_gap_without_each_document(self):
        change = {('L', 0, 0): 'describe', ('M', 0, 1): 'conclude', ('L', 1, 2): None}
        rows = rows_of(self.sizes, lambda r, i, k: change.get((r, i, k), steady(r, i, k)))
        got = t.summarize(rows, {}, [], 100)['beside']
        kept = [r for r in rows if r['L']]
        one = got['per_move']['report']
        self.assertEqual(one['LM'], mi.move_kappa([r['L'] for r in kept], [r['M'] for r in kept], 'report'))
        self.assertEqual(one['share_L'], sum(r['L'] == 'report' for r in kept) / 23)
        self.assertEqual(set(got['per_move']), {*mw.MOVES, mi.OTHER})
        agreed = [r for r in kept if r['M'] == r['D']]
        self.assertEqual(sum(sum(x.values()) for x in got['confusion'].values()), len(agreed))
        self.assertEqual(got['confusion']['report']['describe'], 1)
        want = [t.figures([r for r in rows if r['doc'] != d])['G']['figure'] for d in 'abc']
        self.assertEqual([x['G'] for x in got['without_document']], want)
        self.assertEqual([x['document'] for x in got['without_document']], [1, 2, 3])

    def test_seconds_per_request_and_per_thousand_words(self):
        events = [dict(event='outcome', arm='L', seconds=1.), dict(event='attempt', arm='L', seconds=3.),
                  dict(event='outcome', arm='R', seconds=5.), dict(event='outcome', arm='smoke', seconds=90.),
                  dict(event='sent', arm='L')]
        got = t.summarize(rows_of(self.sizes, steady), {}, events, 500)['beside']['seconds']
        self.assertEqual((got['replies'], got['mean_per_request'], got['median_per_request']), (3, 3., 3.))
        self.assertEqual(got['pass_1_per_1000_words'], 8.)


class ChoiceTests(unittest.TestCase):
    def test_the_reread_is_the_first_drawn_section_of_each_document_in_drawn_order(self):
        drawn = [('b', 2), ('a', 9), ('b', 1), ('c', 4), ('a', 1)]
        self.assertEqual(t.first_sections(drawn), [('b', 2), ('a', 9), ('c', 4)])


class StageTests(unittest.TestCase):
    """The real freeze, sending and reading code on files, against a loopback endpoint. MV-27's plan, journal and
    digests and MV-16's record checks are invented: six sections of 12 sentences in three documents, so 18 requests
    in pass 1 and 9 in pass 2."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/mv32', self.root/'move_local.json'
        self.mv27 = self.root/'moves/mv27-r313'
        self.mv27.mkdir(parents=True)
        self.keys = [('b', 's1'), ('b', 's0'), ('a', 's0'), ('c', 's0'), ('c', 's2'), ('c', 's1')]
        self.smoke_key = ('practice', 's0')
        self.views = {}
        for doc, k in [*self.keys, self.smoke_key]:
            text = [f'Kettle {doc} {k[1:]} thing {i}.' for i in range(12)]
            self.views[doc, k] = dict(heading='Glazes', paragraphs=[
                dict(text=' '.join(f) + ' Unframed.', frame=f) for f in (text[:5], text[5:9], text[9:])])
        inventory = self.root/'inventory'
        inventory.write_text(json.dumps(INVENTORY))
        rendered = mi.render_inventory(INVENTORY)
        jobs = {r: [ml.base.Job(key, c, mt._prompt(self.views[key], c, text, r), arm)
                    for i, key in enumerate(self.keys)
                    for arm, text in ((('O', rendered), ('N', rendered + ' new'))[::-1 if i % 2 else 1])
                    for c in mz.chunks(12, width)] for r, width in (('M', 5), ('D', 10))}
        snapshot = dict(row='MV-27', reused_sha256={'invented.py': 'x'}, inputs_sha256={'invented': 'x'},
                        sections=[dict(section=list(k), sentences=12, order=['O', 'N']) for k in self.keys])
        self.plan = mt.Plan(snapshot, jobs, snapshot['sections'], list(mw.MOVES), {})
        (self.mv27/'freeze.json').write_text(json.dumps(snapshot))
        digest = mz.ec.sha256(self.mv27/'freeze.json')
        with (self.mv27/'requests.jsonl').open('w') as fh:
            for r in 'MD':
                for i, job in enumerate(jobs[r]):
                    labels = [self.cloud_label(r, job.section, k) if job.arm == 'O' else 'apparatus'
                              for k in range(*job.chunk)]
                    fh.write(json.dumps(dict(event='outcome', arm=r, job=i, labels=labels, freeze_sha256=digest)) + '\n')
        (self.mv27/'results.json').write_text('{}')
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        patch(t, 'MV27_SHA256', {name: mz.ec.sha256(self.mv27/name) for name in t.MV27_SHA256})
        patch(t, 'POPULATION', dict(sections=6, documents=3, sentences=72))
        patch(t, 'REREAD', dict(sections=3, documents=3, sentences=36))
        patch(t, 'JOBS', dict(L=18, R=9))
        patch(ml, '_build', side_effect=lambda root: self.plan)
        patch(mz, '_stage_setup', side_effect=lambda *a: (
            {}, dict(development=[list(self.smoke_key)]), {}, dict(inventory=inventory)))
        patch(mz, 'section_views', side_effect=lambda root, record, sections, keys: {k: self.views[k] for k in keys})
        self.merged = patch(t.ml.ms, 'on_main', return_value=True)
        self.cloud = patch(tp, 'cloud_model', side_effect=AssertionError('a cloud transport was asked for'))
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='lease-1'))
        self.server = self.enterContext(FakeServer())
        patch(mt, 'BASE', self.server.base)
        self.server.route('GET', '/v1/models', models(mt.ALIAS, GLIMMER))
        self.server.route('GET', '/running', running(mt.ALIAS))
        self.script = []
        self.server.route('POST', '/v1/chat/completions', self.answer)

    @staticmethod
    def cloud_label(r, key, k):
        return MOVES[(ord(key[0]) + int(key[1][1:]) + k + (r == 'D' and k == 7)) % 3]

    def answer(self, srv, req):
        if self.script:
            got = self.script.pop(0)
            if isinstance(got, int):
                return got, {}, {}
        else:
            asked = re.findall(r'^(\d+)\. SENTENCE: Kettle (\w+) (\d+) thing (\d+)\.$',
                               req['body']['messages'][0]['content'], re.M)
            got = '\n'.join(f'{n}: {self.cloud_label("M", (doc, "s" + s), int(k))}' for n, doc, s, k in asked)
        return 200, {'choices': [{'message': {'content': got}, 'finish_reason': 'stop'}]}, {}

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='move_local', alias=mt.ALIAS, opt_in='MV-32 under D-085', confirmed_by='fixture', threshold='test',
            metric='test', confirmed_at='2026-12-13T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, stage):
        return t.run(stage, self.root, self.out, self.root)

    def journal(self, *arms):
        path = self.out/'requests.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if not arms or r['arm'] in arms]

    def sent(self):
        return [(e['arm'], e['job']) for e in self.journal() if e['event'] == 'sent']

    # --- freeze

    def test_freeze_holds_the_plan_and_no_text_and_sends_nothing(self):
        frozen = self.prepare()
        self.assertEqual((frozen['row'], frozen['population']), ('MV-32', t.POPULATION))
        self.assertEqual((frozen['jobs'], frozen['first_requests']), (dict(smoke=1, L=18, R=9), 27))
        self.assertEqual([tuple(k) for k in frozen['reread']], [('b', 's1'), ('a', 's0'), ('c', 's0')])
        self.assertEqual((frozen['cap'], frozen['smoke_cap'], frozen['attempts'], frozen['draws'], frozen['seed']),
                         (560, 1, 3, 2000, 32001))
        self.assertEqual(frozen['bars'], dict(unanswered=.10, kappa=.40, gap=-.15))
        self.assertEqual(frozen['mv27_sha256'], t.MV27_SHA256)
        self.assertEqual(frozen['local'], dict(base=self.server.base, alias='c0.qwen4-35b-a3b-iq4', timeout=900,
                                               max_tokens=16384, temperature=0, presence_penalty=0))
        self.assertEqual(frozen['module_sha256'], mz.ec.sha256(t.__file__))
        self.assertIn('move_line.py', frozen['reused_sha256'])
        for word in ('Kettle', 'Glazes', 'thing'):
            self.assertNotIn(word, (self.out/'freeze.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)
        self.assertFalse(self.server.srv.requests)
        self.cloud.assert_not_called()

    def test_freeze_stops_on_another_count(self):
        for name, value in (('POPULATION', dict(sections=6, documents=3, sentences=73)),
                            ('REREAD', dict(sections=3, documents=3, sentences=35)), ('JOBS', dict(L=18, R=10))):
            with self.subTest(name), mock.patch.object(t, name, value), self.assertRaisesRegex(SystemExit, 'counts'):
                t.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_freeze_stops_on_another_digest_of_mv27(self):
        for name in ('freeze.json', 'requests.jsonl', 'results.json'):
            path = self.mv27/name
            before = path.read_bytes()
            path.write_bytes(before + b'\n')
            with self.subTest(name), self.assertRaisesRegex(SystemExit, f'MV-27 {name}'):
                t.freeze(self.root, self.out)
            path.write_bytes(before)
        self.plan.snapshot = self.plan.snapshot | dict(row='changed')
        with self.assertRaisesRegex(SystemExit, 'MV-27'):  # the rebuilt plan is not the one MV-27 froze
            t.freeze(self.root, self.out)

    def test_freeze_stops_if_one_prompt_differs_from_the_one_minimax_got_whatever_the_order(self):
        self.plan.jobs['M'].reverse()
        with mock.patch.object(t, 'cloud_labels', return_value={k: {r: ['report'] * 12 for r in 'MD'}
                                                                for k in self.keys}):
            t._build(self.root)  # keyed by section and chunk, not by place in the list
            at = next(i for i, j in enumerate(self.plan.jobs['M']) if j.arm == 'O')
            job = self.plan.jobs['M'][at]
            for changed in ([ml.base.Job(job.section, job.chunk, job.prompt + ' ', 'O')], [], [job, job]):
                with mock.patch.dict(self.plan.jobs, M=self.plan.jobs['M'][:at] + changed
                                     + self.plan.jobs['M'][at + 1:]):
                    with self.assertRaisesRegex(SystemExit, 'prompt'):
                        t._build(self.root)

    # --- refusals

    def test_every_stage_refuses_without_the_record_on_main_the_freeze_or_this_module(self):
        self.prepare()
        for stage in ('smoke', 'local', 'read'):
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'move_local'):
                self.stage(stage)
            for wrong in (dict(opt_in='x'), dict(alias='c0.other'), dict(freeze_sha256='x'), dict(module_sha256='x'),
                          dict(confirmed_by='')):
                self.confirm(**wrong)
                with self.subTest(stage, **wrong), self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(stage)
            self.merged.assert_called_with(self.record)
            self.merged.return_value = True
            with mock.patch.object(t, 'DRAWS', 10), self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(stage)
        self.assertFalse(self.server.srv.requests)
        self.assertFalse((self.out/'requests.jsonl').exists())

    def test_requests_need_a_lease(self):
        self.prepare()
        with mock.patch.dict(os.environ, GQ_LEASE=' '):
            for stage in ('smoke', 'local'):
                with self.assertRaisesRegex(SystemExit, 'lease'):
                    self.stage(stage)
        self.assertFalse(self.server.srv.requests)

    # --- the card

    def card(self, *models_running):
        self.server.route('GET', '/running', running_many(*models_running))

    def test_only_an_idle_muse_glimmer_is_loaded_over(self):
        self.prepare()
        for held in ([('c0.gemma-26b', 'ready')], [(GLIMMER, 'ready'), ('c0.gemma-26b', 'ready')],
                     [(GLIMMER, 'starting')], [(GLIMMER, 'ready'), (mt.ALIAS, 'starting')],
                     [(GLIMMER, 'ready'), ('both-cards', 'ready')], [('c0.muse-glimmer-2', 'ready')]):
            self.card(*held)
            with self.subTest(held=held), self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('smoke')
        self.server.route('GET', '/v1/models', models(GLIMMER))  # the alias is not served
        self.card((GLIMMER, 'ready'))
        with self.assertRaisesRegex(SystemExit, '^waiting'):
            self.stage('smoke')
        self.assertFalse(self.server.chats)
        self.assertFalse(self.sent())
        self.server.route('GET', '/v1/models', models(GLIMMER, mt.ALIAS))
        self.card((GLIMMER, 'ready'), ('c2.qwen3.8-27b-hq', 'ready'))
        self.assertTrue(self.stage('smoke')['complete'])
        self.assertEqual([r['body']['model'] for r in self.server.chats], [mt.ALIAS])

    # --- sending

    def test_smoke_is_one_request_decides_nothing_and_the_pass_waits_for_it(self):
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('local')
        self.assertFalse(self.server.chats)
        self.assertTrue(self.stage('smoke')['complete'])
        self.assertTrue(self.stage('smoke')['complete'])
        self.assertEqual(self.sent(), [('smoke', 0)])
        prompt = self.server.chats[0]['body']['messages'][0]['content']
        self.assertEqual(re.findall(r'SENTENCE: Kettle practice 0 thing (\d)', prompt), list('01234'))
        self.assertEqual({e['start'] for e in self.journal()}, {0})

    def test_a_smoke_without_a_full_answer_or_without_a_reply_is_not_sent_again(self):
        for fault in ('1. report', 500):
            with self.subTest(fault):
                self.out = self.root/f'moves/mv32-{fault}'
                self.prepare()
                self.script = [fault]
                with self.assertRaises(SystemExit):
                    self.stage('smoke')
                with self.assertRaisesRegex(SystemExit, 'reviewed'):
                    self.stage('smoke')
                with self.assertRaisesRegex(SystemExit, 'smoke'):
                    self.stage('local')
                self.assertEqual(self.sent(), [('smoke', 0)])

    def test_pass_two_follows_the_whole_of_pass_one_with_the_same_prompts(self):
        self.prepare()
        self.stage('smoke')
        self.assertTrue(self.stage('local')['complete'])
        self.assertEqual(self.sent()[1:], [('L', i) for i in range(18)] + [('R', i) for i in range(9)])
        prompts = [r['body']['messages'][0]['content'] for r in self.server.chats][1:]
        self.assertEqual(prompts[18:], prompts[0:3] + prompts[6:9] + prompts[9:12])
        theirs = [j.prompt for j in self.plan.jobs['M'] if j.arm == 'O']
        self.assertEqual(prompts[:18], theirs)
        self.assertEqual({(e['lease_id'], e['start']) for e in self.journal('L', 'R')}, {('lease-1', 1)})
        before = len(self.server.chats)
        self.assertTrue(self.stage('local')['complete'])
        self.assertEqual(len(self.server.chats), before)

    def test_pass_two_is_never_sent_while_a_job_of_pass_one_is_open(self):
        self.prepare()
        self.stage('smoke')
        with mock.patch.object(t, 'CAP', 10):  # a stop in pass 1
            self.confirm_again()
            self.assertFalse(self.stage('local')['complete'])
            self.assertFalse(self.stage('local')['complete'])
        self.assertEqual({a for a, _ in self.sent()}, {'smoke', 'L'})
        plan = t._build(self.root)
        with mock.patch.dict(plan.jobs, L=[]), self.assertRaisesRegex(SystemExit, 'pass 1'):
            t._pass_one_complete(dict(L=18), {('L', i): [] for i in range(17)})

    def confirm_again(self):
        """A new freeze under a patched constant, the journal carried over to it."""
        old = (self.out/'requests.jsonl').read_text()
        digest = mz.ec.sha256(self.out/'freeze.json')
        (self.out/'freeze.json').unlink()
        self.prepare()
        (self.out/'requests.jsonl').write_text(old.replace(digest, mz.ec.sha256(self.out/'freeze.json')))

    def test_a_stopped_start_resumes_in_mid_section_and_sends_no_finished_job_again(self):
        self.prepare()
        self.stage('smoke')
        ok = '\n'.join(f'{i}. report' for i in range(1, 6))
        self.script = [ok, 'no', 500]
        with self.assertRaisesRegex(SystemExit, '^waiting'):
            self.stage('local')
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read')
        self.assertEqual([(e['event'], e['job'], e['attempt']) for e in self.journal('L')],
                         [('sent', 0, 1), ('outcome', 0, 1), ('sent', 1, 1), ('attempt', 1, 1), ('sent', 1, 2)])
        with mock.patch.dict(os.environ, GQ_LEASE='lease-2'):
            self.assertTrue(self.stage('local')['complete'])
        later = [e for e in self.journal('L', 'R') if e['start'] == 2]
        self.assertEqual({e['lease_id'] for e in later}, {'lease-2'})
        self.assertEqual((later[0]['job'], later[0]['attempt']), (1, 2))
        self.assertNotIn(('L', 0), [(e['arm'], e['job']) for e in later])
        self.assertEqual(sum(e['event'] == 'outcome' for e in self.journal('L', 'R')), 27)
        got = self.stage('read')['beside']['reread']
        # The first drawn section was read once in both starts, the other two wholly in the second.
        self.assertEqual((got['same start']['sentences'], got['different starts']['sentences']), (24, 12))

    def test_three_replies_without_a_full_answer_leave_the_sentences_unanswered(self):
        self.prepare()
        self.stage('smoke')
        lines = lambda numbers: '\n'.join(f'{i}. report' for i in numbers)
        self.script = [lines(range(1, 7)), lines(range(6)), lines(range(1, 5))]  # a line too many, a line 0, one short
        self.assertTrue(self.stage('local')['complete'])
        first = [e for e in self.journal('L') if e['job'] == 0]
        self.assertEqual([e['event'] for e in first], ['sent', 'attempt', 'sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual(first[-1]['labels'], [None] * 5)
        got = self.stage('read')
        self.assertEqual(got['unanswered_share'], 5 / 72)
        self.assertEqual(got['figures']['sentences'], 67)
        self.assertEqual(got['counts']['L'], dict(requests=20, replies=20, failed_jobs=1, length_cuts=0))

    def test_a_reached_cap_smoke_included_decides_no_reading(self):
        with mock.patch.object(t, 'CAP', 10):
            self.prepare()
            self.stage('smoke')
            for _ in range(2):
                got = self.stage('local')
                self.assertEqual((got['complete'], len(self.server.chats)), (False, 10))
                self.assertIn('cap; planner decision', got['stop'])
            with self.assertRaisesRegex(SystemExit, 'no outcome'):
                self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def test_no_cloud_transport_is_made_or_can_be(self):
        self.prepare()
        with mock.patch.object(mt.LOCAL, 'Client', wraps=mt.LOCAL.Client) as client:
            for stage in ('smoke', 'local', 'read'):
                self.stage(stage)
        self.cloud.assert_not_called()
        self.assertEqual({c.args[0] for c in client.call_args_list}, {self.server.base})
        source = Path(t.__file__).read_text()
        for name in ('trial_provider', 'cloud_model', 'urllib', 'ml.run', 'base.run', '_send('):
            self.assertNotIn(name, source)
        for base in ('https://api.minimax.io/v1', 'https://api.deepseek.com'):
            with self.assertRaisesRegex(SystemExit, 'refused'):
                mt.LOCAL.Client(base)

    # --- reading

    def test_every_label_lands_on_its_sentence_and_one_read(self):
        self.prepare()
        self.stage('smoke')
        self.stage('local')
        with mock.patch.object(t, 'summarize', side_effect=t.summarize) as read:
            got = self.stage('read')
        rows = read.call_args.args[0]
        self.assertEqual([(r['section'], r['pos']) for r in rows], [(k, i) for k in self.keys for i in range(12)])
        for r in rows:
            for reader in 'LMD':
                self.assertEqual(r[reader], self.cloud_label('M' if reader == 'L' else reader, r['section'], r['pos']))
            self.assertEqual('R' in r, r['section'] in [('b', 's1'), ('a', 's0'), ('c', 's0')])
        self.assertEqual((got['row'], got['number'], got['freeze_sha256']),
                         ('MV-32', 2, mz.ec.sha256(self.out/'freeze.json')))
        self.assertEqual(got, json.loads((self.out/'results.json').read_text()))
        self.assertEqual(got['lease_ids'], ['lease-1'])
        self.assertNotIn('Kettle', (self.out/'results.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')


class ModuleTests(unittest.TestCase):
    def test_the_rows_constants(self):
        self.assertEqual(t.POPULATION, dict(sections=76, documents=22, sentences=1531))
        self.assertEqual(t.REREAD, dict(sections=22, documents=22, sentences=439))
        self.assertEqual((t.JOBS, t.CAP, t.SMOKE_CAP, t.SEED, t.DRAWS), (dict(L=337, R=97), 560, 1, 32001, 2000))
        note = (Path(t.__file__).parents[1]/'docs/discovery/move-line-r313.md').read_text()
        for name, digest in t.MV27_SHA256.items():
            self.assertIn(digest, next(x for x in note.splitlines()[-8:] if x.startswith(name)))

    def test_command_line(self):
        with mock.patch.object(t, 'run', return_value=dict(complete=False, stop='cap')) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(t.main(['local']), 2)
            self.assertEqual(run.call_args.args[0], 'local')
        for stage in ([], ['cloud']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(stage)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_and_the_rule_in_the_rows_words(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'strong-model review', "planner's merge", 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertEqual((record['alias'], record['lease_claim']), (mt.ALIAS, f'llm={mt.ALIAS}'))
        self.assertIn('D-085', record['opt_in'])
        for reading in t.READINGS:
            self.assertIn(reading, record['threshold'])
        row = (Path(t.__file__).parents[1]/'docs/todo-09-corpus.md').read_text()
        for field in ('population', 'passes', 'metric', 'threshold', 'bars_rule', 'consequences', 'beside', 'limits',
                      'caps_and_card', 'order', 'known_before_freeze'):
            self.assertIn(record[field], row)
        self.assertIn('0.55', record['bars_plainly'])
        self.assertEqual((record['cap'], record['seed'], record['draws']), (t.CAP, t.SEED, t.DRAWS))


if __name__ == '__main__':
    unittest.main()
