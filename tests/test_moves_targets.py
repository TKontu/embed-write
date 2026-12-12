"""MV-20 uses invented sections, a fake cloud reader and a loopback local reader."""
import json
import math
import os
import socket
from pathlib import Path
import tempfile
import unittest
import urllib.request
from unittest import mock

import numpy as np

from experiments import moves_reader_local as old
from experiments import moves_zones as mz
from tests.test_zone_reader_local import FakeServer, models, running


class DisplayTests(unittest.TestCase):
    def setUp(self):
        self.long = 'Uncut ' * 120 + 'end.'
        self.view = {'heading': 'Shapes', 'paragraphs': [
            {'text': 'A circle. Background.', 'frame': ['A circle.']},
            {'text': self.long + ' A square.', 'frame': [self.long, 'A  square.']}]}

    def assert_target_display(self, prompt):
        items = ('Heading: Shapes\n\nA circle. Background.\n\n' + self.long +
                 ' A square.\n\nSentences to label:\n1. SENTENCE: ' + self.long +
                 '\n2. SENTENCE: A square.\n')
        self.assertEqual(prompt, mz.PROMPT_MOVE.replace('{inventory}', 'inventory').replace('{items}', items))

    def test_context_and_full_separate_targets(self):
        from experiments import moves_targets as t
        self.assert_target_display(t._prompt(self.view, (1, 3), 'inventory', 'L'))

    def test_control_is_mv18_prompt_byte_for_byte(self):
        from experiments import moves_targets as t
        expected = old.mz.section_prompt(mz.PROMPT_MOVE, self.view, 'moves', (1, 3), 'inventory', dot=True)
        self.assertEqual(t._prompt(self.view, (1, 3), 'inventory', 'C').encode(), expected.encode())


class DrawTests(unittest.TestCase):
    def test_seeded_draw_in_returned_doc_order_and_every_spent_list_excluded(self):
        from experiments import moves_targets as t
        docs = [f'd{i:02}' for i in range(48)]
        sections = {(d, k): {'sentences': list(range(10)), 'paragraphs': [0, 1, 2], 'touched': True}
                    for d in reversed(docs) for k in ('b', 'a')}
        spent = [('spent', str(i)) for i in range(6)]
        sections.update(dict.fromkeys(spent, sections[docs[0], 'b']))
        for key, n, p in [('short', 9, 3), ('long', 41, 3), ('few', 10, 2)]:
            sections['ineligible', key] = {'sentences': list(range(n)), 'paragraphs': list(range(p))}
        freezes = [dict(zip(('development', 'main', 'reread'), ([k] for k in spent[i:i+3])))
                   for i in (0, 3)]
        rng = np.random.default_rng(10301)
        expected = [(docs[i], ('a', 'b')[rng.integers(0, 2)]) for i in rng.choice(48, 40, replace=False)]
        with mock.patch.object(t, 'EXPECTED', dict(sections=96, documents=48, sentences=960)):
            for _ in range(2):
                counts, draw = t._draw(sections, freezes)
                self.assertEqual(draw, expected)
                self.assertEqual(counts, t.EXPECTED)
        with self.assertRaisesRegex(SystemExit, 'counts'):
            t._draw(sections, freezes)


def pair(k=.3, lo=.25, drop=0):
    return {'all': {'kappa': k, 'interval': [lo, .9]}, 'early': {'kappa': drop}, 'late': {'kappa': 0}}


class ReadingTests(unittest.TestCase):
    def test_all_ordered_readings_at_exact_bars(self):
        from experiments import moves_targets as t
        high = math.nextafter(.1, 1)
        low = math.nextafter(.4, 0)
        cases = [
            ((high, 0, 0), pair(1, 1), pair(1, 1), 1, None),
            ((0, high, 0), pair(1, 1), pair(drop=high), 2, None),
            ((0, 0, 0), pair(drop=high), pair(drop=high), 2, None),
            ((.1, .1, .1), pair(.55, .4, high), pair(drop=high), 3, 'LM'),
            ((0, 0, 0), pair(.55, .4), pair(.56, .4), 3, 'LD'),
            ((0, 0, high), pair(low, 0, .1), pair(1, 1), 4, None),
            ((0, 0, 0), pair(low, 0), pair(.4, .3, high), 5, None),
            ((0, 0, 0), pair(math.nextafter(.55, 0), .4), pair(.55, low), 5, None),
            ((0, 0, 0), pair(None, None), pair(.2, 0), 5, None),
            ((0, 0, 0), pair(float('nan'), None, None), pair(drop=high), 2, None),
        ]
        for shares, lm, ld, number, holding in cases:
            with self.subTest(shares=shares, lm=lm, ld=ld):
                self.assertEqual(t._decision(dict(zip('LMD', shares)), {'LM': lm, 'LD': ld}), (number, holding))

    def test_pairwise_answered_sorted_document_bootstrap_fresh_in_each_scope(self):
        from experiments import moves_targets as t
        rows = [dict(doc=doc, pos=pos, L=l, M=m, D=d)
                for doc, pos, l, m, d in [('z', 0, 'a', 'a', None), ('a', 1, 'b', 'a', 'a'),
                                          ('z', 5, 'b', None, 'b'), ('m', 9, 'a', 'b', 'a')]]
        rng = np.random.default_rng
        with mock.patch.object(t.np.random, 'default_rng', wraps=rng) as gen:
            figs = t._pairs(rows)
        self.assertEqual(gen.call_args_list, [mock.call(91000120)] * 9)
        for p in ('LM', 'LD', 'MD'):
            for scope in ('all', 'early', 'late'):
                use = [r for r in rows if None not in [r[x] for x in p] and
                       (scope == 'all' or (r['pos'] < 5) == (scope == 'early'))]
                keys = sorted({r['doc'] for r in use})
                idx = [keys.index(r['doc']) for r in use]
                a, b = ([r[x] for r in use] for x in p)
                draws = [old.mi.kappa(a, b, np.bincount(d, minlength=len(keys))[idx])
                         for d in rng(91000120).integers(0, len(keys), size=(2000, len(keys)))]
                vals = [v for v in draws if math.isfinite(v)]
                got = figs[p][scope]
                self.assertEqual((got['n'], got['left_out']), (len(use), 2000-len(vals)))
                if vals:
                    np.testing.assert_allclose(got['interval'], np.quantile(vals, [.025, .975]))
                else:
                    self.assertEqual(got['interval'], [None, None])

    def test_rival_runs_only_for_selected_holding_pair(self):
        from experiments import moves_targets as t
        callback = mock.Mock(return_value={'rivals_not_beaten': ['ep52']})
        for number in (1, 2, 4, 5):
            t._consequence(number, None, callback)
        callback.assert_not_called()
        result = t._consequence(3, 'LD', callback)
        callback.assert_called_once_with('LD')
        self.assertIn('steady, but says no more than ep52', result['consequence'])
        callback.return_value = {'rivals_not_beaten': []}
        self.assertEqual(t._consequence(3, 'LM', callback)['consequence'], 'MV-22')


class StageTests(unittest.TestCase):
    def setUp(self):
        from experiments import moves_targets as t
        self.t = t
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / 'experiment'
        self.record = self.root / 'moves_targets.json'
        self.server = self.enterContext(FakeServer())
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='invented'))
        self.enterContext(mock.patch.object(t, 'BASE', self.server.base))
        self.server.route('GET', '/v1/models', models(t.ALIAS))
        self.server.route('GET', '/running', running(t.ALIAS))
        self.labels = '\n'.join(f'{i}. other' for i in range(1, 11))
        self.server.route('POST', '/v1/chat/completions', lambda *_: (200, {'choices': [
            {'message': {'content': self.labels}, 'finish_reason': 'stop'}]}, {}))
        self.cloud = mock.Mock(return_value=self.labels)
        self.cloud.last_failure_meta = None
        self.factory = self.enterContext(mock.patch.object(t.tp, 'cloud_model', return_value=self.cloud))
        self.enterContext(mock.patch.object(t, 'EXPECTED', dict(sections=1, sentences=10, documents=1)))
        self.enterContext(mock.patch.object(t, 'DRAW_SIZE', 1))
        self.enterContext(mock.patch.object(t, 'DRAWS', 12))
        main, dev = ('invented', 'section'), ('practice', 'section')
        self.sections = {key: {'sentences': [f'{key[0]}-{i}' for i in range(10)], 'paragraphs': [0, 1, 2]}
                         for key in (main, dev)}
        views = {k: {'heading': 'Shapes', 'paragraphs': [
            {'text': ' '.join(s['sentences']), 'frame': s['sentences']}]} for k, s in self.sections.items()}
        prior = dict(development=[list(dev)], main=[], reread=[], ep52_files_sha256={}, record_sha256='fixture')
        source = self.root / 'moves/zones2-r313'
        source.mkdir(parents=True)
        old_source = self.root / 'moves/zones-r313'
        old_source.mkdir()
        for folder in (source, old_source):
            (folder/'freeze.json').write_text(json.dumps(prior))
        paths = {k: self.root/k for k in ('inventory', 'mv09_freeze')}
        paths['mv10_freeze'] = old_source/'freeze.json'
        paths['inventory'].write_text(json.dumps(dict(moves=[dict(name='shape', definition='x', **{'not': 'y'})],
                                                      other='Other', procedure=['Shape?'])))
        paths['mv09_freeze'].write_text(json.dumps({'draws': {'1': [], '2': [], '3': []}}))
        rec = {'inputs': {k: {'path': str(p), 'sha256': mz.ec.sha256(p)} for k, p in paths.items()}}
        self.enterContext(mock.patch.object(mz, '_stage_setup', return_value=(rec, prior, self.sections, paths)))
        self.enterContext(mock.patch.object(mz, 'section_views', return_value=views))

    def prepare(self):
        frozen = self.t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(gate='moves_targets', alias=self.t.ALIAS,
            opt_in='D-078 invented naming', confirmed_at='2026-12-12T00:00:00Z', confirmed_by='fixture',
            threshold='test', metric='test', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(self.t.__file__)) | overrides))

    def stage(self, stage, **kwargs):
        return self.t.run(stage, self.root, self.out, self.root, **kwargs)

    def job_events(self, arm, job=0):
        rows = [json.loads(line) for line in (self.out/'requests.jsonl').read_text().splitlines()]
        return [r for r in rows if (r['arm'], r['job']) == (arm, job)]

    def test_local_chat_failure_waits_and_resumes_same_attempt(self):
        self.prepare()
        self.stage('smoke')
        with mock.patch.dict(self.server.srv.routes, {
                ('POST', '/v1/chat/completions'): lambda *_: (500, {}, {})}):
            with self.assertRaisesRegex(SystemExit, '^waiting: .*500'):
                self.stage('local')
        self.assertEqual([r['event'] for r in self.job_events('L')], ['sent'])
        self.assertTrue(self.stage('local')['complete'])
        self.assertEqual([(r['event'], r['attempt']) for r in self.job_events('L')],
                         [('sent', 1), ('sent', 1), ('outcome', 1)])

    def test_failed_card_checks_wait_before_send_and_resume(self):
        self.prepare()
        self.stage('smoke')
        with mock.patch.dict(self.server.srv.routes, {('GET', '/running'): lambda *_: (500, {}, {})}):
            with self.assertRaisesRegex(SystemExit, '^waiting:'):
                self.stage('local')
        # A bound, non-listening loopback port refuses connections. Keep the
        # frozen base intact and redirect just the client's test connection.
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            base = f'http://127.0.0.1:{sock.getsockname()[1]}/v1'
            client = self.t.LOCAL.Client(base)
            with mock.patch.object(self.t.LOCAL, 'Client', return_value=client):
                with self.assertRaisesRegex(SystemExit, '^waiting:'):
                    self.stage('local')
        self.assertEqual(self.job_events('L'), [])
        self.assertEqual(len(self.server.chats), 1)
        self.assertTrue(self.stage('local')['complete'])
        self.assertEqual([(r['event'], r['attempt']) for r in self.job_events('L')],
                         [('sent', 1), ('outcome', 1)])

    def test_cloud_outage_waits_incomplete_then_resumes(self):
        self.prepare()
        self.stage('smoke')
        self.cloud.last_failure_meta = {'kind': 'http_status', 'http_status': 503}
        self.cloud.side_effect = self.t.tp.TrialProviderError('HTTP 503')
        sleep = mock.Mock()
        stop = self.stage('cloud', sleep=sleep)
        self.assertFalse(stop['complete'])
        self.assertTrue(stop['stop'].startswith('waiting:'))
        self.assertEqual(sleep.call_args_list, [mock.call(mz.BACKOFF), mock.call(2 * mz.BACKOFF)])
        self.assertEqual([r['event'] for r in self.job_events('M')], ['sent'] * 3)
        with self.assertRaisesRegex(SystemExit, 'outcome'):
            self.stage('read')
        self.cloud.side_effect = None
        self.assertTrue(self.stage('cloud')['complete'])
        self.assertEqual([(r['event'], r['attempt']) for r in self.job_events('M')],
                         [('sent', 1)] * 4 + [('outcome', 1)])

    def test_cloud_two_losses_then_reply_count_as_one_attempt_in_read(self):
        self.prepare()
        self.stage('smoke')
        err = self.t.tp.TrialProviderError('timeout')
        self.cloud.side_effect = [err, err] + [self.labels] * 5
        sleep = mock.Mock()
        self.assertTrue(self.stage('cloud', sleep=sleep)['complete'])
        self.assertEqual(sleep.call_args_list, [mock.call(mz.BACKOFF), mock.call(2 * mz.BACKOFF)])
        self.assertEqual([(r['event'], r['attempt']) for r in self.job_events('M')],
                         [('sent', 1)] * 3 + [('outcome', 1)])
        self.stage('local')
        self.stage('control')
        self.assertEqual(self.stage('read')['counts']['M'],
                         dict(requests=4, attempts=2, failed_jobs=0, length_cuts=0))

    def test_three_interrupted_starts_preserve_the_first_cloud_attempt(self):
        self.prepare()
        self.stage('smoke')
        self.cloud.side_effect = KeyboardInterrupt
        for _ in range(3):
            with self.assertRaises(KeyboardInterrupt):
                self.stage('cloud')
        self.cloud.side_effect = None
        self.assertTrue(self.stage('cloud')['complete'])
        self.assertEqual([(r['event'], r['attempt']) for r in self.job_events('M')],
                         [('sent', 1)] * 4 + [('outcome', 1)])

    def test_cloud_credentials_refused_once_without_key_in_journal_or_stop(self):
        self.prepare()
        self.stage('smoke')
        for status in (401, 403):
            self.cloud.last_failure_meta = dict(kind='http_status', http_status=status)
            self.cloud.side_effect = self.t.tp.TrialProviderError('invented private value', retryable=False)
            with self.assertRaisesRegex(SystemExit, '^refused: credential$'):
                self.stage('cloud')
        self.assertEqual([(r['event'], r['attempt']) for r in self.job_events('M')], [('sent', 1)] * 2)
        self.assertNotIn('invented private value', (self.out/'requests.jsonl').read_text())

    def test_cloud_transport_retries_debit_shared_cap(self):
        self.enterContext(mock.patch.dict(self.t.CAPS, cloud=4))
        self.prepare()
        self.stage('smoke')
        self.cloud.side_effect = self.t.tp.TrialProviderError('HTTP 429')
        stop = self.stage('cloud', sleep=mock.Mock())
        self.assertFalse(stop['complete'])
        self.assertIn('cloud cap', stop['stop'])
        self.assertEqual(stop['requests'], 4)
        self.assertEqual([(r['event'], r['attempt']) for r in self.job_events('M')], [('sent', 1)] * 2)
        self.assertEqual(self.stage('cloud'), stop)

    def test_provider_error_in_a_200_body_waits_and_keeps_the_attempt(self):
        self.prepare()
        self.stage('smoke')
        self.cloud.last_failure_meta = dict(kind='no_choices', provider_code=1002)
        self.cloud.side_effect = self.t.tp.TrialProviderError('invented failure')
        sleep = mock.Mock()
        stop = self.stage('cloud', sleep=sleep)
        self.assertFalse(stop['complete'])
        self.assertRegex(stop['stop'], '^waiting: .*no_choices.*1002')
        self.assertEqual(sleep.call_args_list, [mock.call(mz.BACKOFF), mock.call(2 * mz.BACKOFF)])
        self.assertEqual([(r['event'], r['attempt']) for r in self.job_events('M')], [('sent', 1)] * 3)
        self.cloud.side_effect = None
        self.assertTrue(self.stage('cloud')['complete'])
        self.assertEqual(self.job_events('M')[-1]['event'], 'outcome')
        self.assertNotIn(None, self.job_events('M')[-1]['labels'])

    def test_only_three_received_bad_replies_exhaust_the_job(self):
        self.prepare()
        self.stage('smoke')
        kinds = iter(['connection', 'timeout', 'not_json', 'http_status', 'connection', 'empty', 'length'])
        def reply(*args, **kwargs):
            kind = next(kinds, None)
            if kind is None:
                return self.labels
            self.cloud.last_failure_meta = dict(kind=kind)
            raise self.t.tp.TrialProviderError('invented failure')
        self.cloud.side_effect = reply
        sleep = mock.Mock()
        self.assertTrue(self.stage('cloud', sleep=sleep)['complete'])
        self.assertEqual(sleep.call_args_list, [mock.call(mz.BACKOFF), mock.call(2 * mz.BACKOFF)] * 2)
        events = self.job_events('M')
        self.assertEqual([r['attempt'] for r in events if r['event'] == 'sent'], [1, 1, 1, 2, 2, 2, 3])
        self.assertEqual(events[-1]['event'], 'outcome')
        self.assertEqual(events[-1]['labels'], [None] * 5)
        self.assertTrue(events[-1]['cut'])

    def test_cloud_smoke_reports_its_own_ceiling(self):
        self.prepare()
        self.cloud.side_effect = KeyboardInterrupt
        for _ in range(6):
            with self.assertRaises(KeyboardInterrupt):
                self.stage('smoke')
        stop = self.stage('smoke')
        self.assertFalse(stop['complete'])
        self.assertIn('smoke', stop['stop'])
        self.assertIn('6', stop['stop'])

    def test_freeze_stops_if_rebuilt_counts_drift(self):
        self.sections['invented', 'section']['sentences'].append('extra')
        with self.assertRaisesRegex(SystemExit, 'counts'):
            self.t.freeze(self.root, self.out)
        self.assertFalse((self.out/'freeze.json').exists())

    def test_every_sender_checks_record_alias_freeze_module_and_rebuilt_prompts(self):
        self.prepare()
        for stage in ('cloud', 'local', 'smoke', 'control'):
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'moves_targets'):
                self.stage(stage)
            for key in ('alias', 'opt_in', 'freeze_sha256', 'module_sha256'):
                self.confirm(**{key: 'wrong'})
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            with mock.patch.object(self.t, '_prompt', return_value='changed'), self.assertRaisesRegex(SystemExit, 'freeze'):
                self.stage(stage)
        self.factory.assert_not_called()
        self.assertFalse(self.server.srv.requests)

    def test_card_lease_and_transport_settings(self):
        self.prepare()
        for stage in ('local', 'control', 'smoke'):
            with mock.patch.dict(os.environ, GQ_LEASE=''), self.assertRaisesRegex(SystemExit, 'lease'):
                self.stage(stage)
        self.assertFalse(self.server.srv.requests)
        self.server.route('GET', '/running', running('c0.occupied'))
        with self.assertRaisesRegex(SystemExit, 'card'):
            self.stage('smoke')
        self.assertFalse(self.server.chats)
        self.server.route('GET', '/running', running(self.t.ALIAS))
        with mock.patch.object(urllib.request.OpenerDirector, 'open', autospec=True,
                               side_effect=urllib.request.OpenerDirector.open) as opened:
            self.stage('smoke')
            self.stage('local')
            self.stage('control')
        self.assertTrue(all(call.kwargs['timeout'] == 900 for call in opened.call_args_list))
        self.assertEqual(len(self.server.chats), 5)
        for chat in self.server.chats:
            self.assertEqual((chat['body']['max_tokens'], chat['body']['model'], chat['body']['temperature'],
                              chat['body']['presence_penalty']), (16384, self.t.ALIAS, 0, 0))
        paths = [r['path'] for r in self.server.srv.requests]
        for i, path in enumerate(paths):
            if path.endswith('/chat/completions'):
                self.assertEqual(paths[i-1], '/running')
        for stage in ('control', 'local'):
            self.server.route('GET', '/running', running('c0.occupied'))
            self.assertTrue(self.stage(stage)['complete'])
        self.assertEqual(len(self.server.chats), 5)

    def test_cap_counts_smoke_retry_and_reread_and_resume_skips_outcomes(self):
        self.enterContext(mock.patch.dict(self.t.CAPS, cloud=7))
        self.prepare()
        self.stage('smoke')
        self.cloud.side_effect = ['invalid'] + [self.labels] * 5
        with mock.patch.object(mz, 'parse_labels', wraps=mz.parse_labels) as parse:
            got = self.stage('cloud')
        self.assertEqual(parse.call_count, 5)
        self.assertEqual(self.cloud.call_count, 7)
        self.assertFalse(got['complete'])
        self.assertIn('cap', got['stop'])
        self.assertEqual(self.stage('cloud'), got)
        self.assertEqual(self.cloud.call_count, 7)
        with self.assertRaisesRegex(SystemExit, 'outcome'):
            self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def test_smoke_precedes_passes_and_local_smoke_debits_only_new_arm(self):
        self.enterContext(mock.patch.dict(self.t.CAPS, local=2, control=2))
        self.prepare()
        for stage in ('cloud', 'control', 'local'):
            with self.assertRaisesRegex(SystemExit, 'smoke'):
                self.stage(stage)
        self.stage('smoke')
        self.assertFalse(self.stage('local')['complete'])
        self.assertTrue(self.stage('control')['complete'])
        self.assertEqual(len(self.server.chats), 4)

    def test_resume_after_occupied_card_and_read_from_all_outcomes(self):
        self.prepare()
        self.stage('smoke')
        def occupy(*_):
            self.server.route('GET', '/running', running('c0.busy'))
            return 200, {'choices': [{'message': {'content': self.labels}, 'finish_reason': 'stop'}]}, {}
        self.server.route('POST', '/v1/chat/completions', occupy)
        with self.assertRaisesRegex(SystemExit, 'card'):
            self.stage('local')
        self.server.route('GET', '/running', running(self.t.ALIAS))
        self.stage('local')
        self.assertEqual(len(self.server.chats), 3)
        self.server.route('GET', '/running', running(self.t.ALIAS))
        self.server.route('POST', '/v1/chat/completions', lambda *_: (200, {'choices': [
            {'message': {'content': self.labels}, 'finish_reason': 'stop'}]}, {}))
        self.stage('control')
        self.stage('cloud')
        result = self.stage('read')
        self.assertEqual(result['reading'], 'the display still loses targets')
        self.assertEqual(result['pairs']['LD']['all']['n'], 10)
        self.assertEqual(result['beside']['reread']['n'], 10)
        with self.assertRaisesRegex(SystemExit, 'results'):
            self.stage('read')

    def test_local_smoke_cap_and_card_check_before_retry(self):
        self.prepare()
        def cut_and_occupy(*_):
            self.server.route('GET', '/running', running('c0.occupied'))
            return 200, {'choices': [{'message': {'content': ''}, 'finish_reason': 'length'}]}, {}
        self.server.route('POST', '/v1/chat/completions', cut_and_occupy)
        with self.assertRaisesRegex(SystemExit, 'card'):
            self.stage('smoke')
        self.assertEqual(len(self.server.chats), 1)
        self.server.route('GET', '/running', running(self.t.ALIAS))
        stop = self.stage('smoke')
        self.assertFalse(stop['complete'])
        self.assertIn('smoke', stop['stop'])
        self.assertIn('2', stop['stop'])
        self.assertEqual(len(self.server.chats), 2)
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('cloud')
        self.factory.assert_not_called()

    def test_occupied_card_prevents_either_main_local_arm_from_sending(self):
        self.prepare()
        self.stage('smoke')
        self.server.route('GET', '/running', running('c0.occupied'))
        for stage in ('local', 'control'):
            with self.assertRaisesRegex(SystemExit, 'card'):
                self.stage(stage)
        self.assertEqual(len(self.server.chats), 1)


class ContextBoundaryTests(unittest.TestCase):
    def test_cross_paragraph_frame_text_is_not_appended_to_section_context(self):
        from experiments import moves_targets as t
        view = dict(heading='Invented', paragraphs=[
            dict(text='A line crosses', frame=['A line crosses a boundary.']),
            dict(text='a boundary. Then stops.', frame=['Then stops.'])])
        prompt = t._prompt(view, (0, 1), 'inventory', 'M')
        self.assertTrue(prompt.endswith(
            'Heading: Invented\n\nA line crosses\n\na boundary. Then stops.\n\n'
            'Sentences to label:\n1. SENTENCE: A line crosses a boundary.\n'))


class RivalTests(unittest.TestCase):
    def test_mv16_rivals_receive_only_selected_pair_agreements_and_paired_difference(self):
        from experiments import moves_targets as t
        rows = [dict(section=(f'd{i}', f's{i}'), sid=str(i), L=l, M=m, D=d)
                for i, (l, m, d) in enumerate([('a', 'b', 'a'), ('b', 'a', 'b'), ('a', 'a', 'b'),
                                               (None, 'a', 'a'), ('b', 'a', None)])]
        plan = t.Plan({}, {}, rows, ['a', 'b'], {})
        C = mz.resample_counts(5, draws=15)
        with mock.patch.object(mz, 'ep52_scores', return_value=({}, {})), \
                mock.patch.object(mz, 'resample_counts', return_value=C), \
                mock.patch.object(mz, 'rival_kappas', wraps=mz.rival_kappas) as rivals:
            got = t._rivals(None, plan, rows, 'LD')
        self.assertEqual(got['pair'], 'LD')
        self.assertEqual(got['agreed'], 2)
        y, doc, weights, preds, bounds = rivals.call_args.args
        self.assertEqual(y, ['a', 'b'])
        self.assertEqual(doc, [0, 1])
        self.assertEqual(set(preds), {'heading', 'document', 'ep52'})
        values = mz.rival_kappas(y, doc, weights, preds, bounds)
        main = mz.kappa_with_ci(['a', 'b', 'a'], ['a', 'b', 'b'], [0, 1, 2], C)
        for name in preds:
            diff = mz.diff_ci(main, values[name])
            self.assertEqual(got['reader_beyond_rival'][name],
                             dict(**diff, beaten=bool(diff['point'] > 0 and diff['ci'][0] > 0)))

class RecordTests(unittest.TestCase):
    def test_confirmed_threshold_includes_the_readings_header(self):
        from experiments import moves_targets as t
        threshold = t.preregistration.require_confirmed(t.GATE)['threshold']
        self.assertIn('exhaustive, in this order, unrounded; a kappa that is not a number meets no bar', threshold)
