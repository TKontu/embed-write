"""MV-18 uses invented inputs and a loopback fake throughout."""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import moves_inventory as mi
from tests.test_zone_reader_local import ALIAS, FakeServer, running


class RuleTests(unittest.TestCase):
    def test_order_and_unrounded_boundaries(self):
        from experiments import moves_reader_local as local
        weak = "sentence moves do not hold with the local reader either"
        steady = "the local reader does not answer steadily on sentence moves"
        holds = "sentence moves hold between the local reader and a cloud reader"
        uncertain = "cannot tell at this size"
        cases = [
            (math.nextafter(.1, 1), (.9, .8), (.9, .8), steady),
            (.1, (.55, .4), (.3, .2), holds),
            (.1, (None, None), (.55, .4), holds),
            (0, (math.nextafter(.55, 0), .4), (.3, .2), uncertain),
            (0, (.55, math.nextafter(.4, 0)), (.3, .2), uncertain),
            (0, (.4, 0), (.3, 0), uncertain),
            (0, (math.nextafter(.4, 0), 0), (.3, 0), weak),
            (0, (float('nan'), None), (.3, .2), uncertain),
        ]
        for unanswered, lm, ld, expected in cases:
            with self.subTest(lm=lm, ld=ld, unanswered=unanswered):
                self.assertEqual(local.reading(unanswered, lm, ld), expected)

    def test_import_preserves_sources(self):
        names = ('moves_zones', 'moves_inventory', 'zone_reader_local', 'public_roles', 'trial_provider')
        root = Path(mi.__file__).parent

        def hashes():
            return [hashlib.sha256((root / (name + '.py')).read_bytes()).digest() for name in names]

        before = hashes()
        from experiments import moves_reader_local as local
        importlib.reload(local)
        self.assertEqual(hashes(), before)

    def test_every_pair_uses_same_seeded_document_draw(self):
        from experiments import moves_reader_local as local
        # The middle document has two sentences. Sorted keys are a, b, z.
        docs = ['z', 'b', 'b', 'a']
        votes = {'L': ['x', 'y', 'x', 'x'], 'M': ['x', 'x', 'y', 'x'], 'D': ['y', 'x', 'x', 'x']}
        idx = np.random.default_rng(91000118).integers(0, 3, size=(2000, 3))
        weights = [np.bincount(row, minlength=3)[[2, 1, 1, 0]].tolist() for row in idx]
        original = mi.kappa
        got_weights = {pair: [] for pair in ('LM', 'LD', 'MD')}

        def trace(a, b, w=None):
            if w is not None:
                pair = next(p for p in got_weights if list(a) == votes[p[0]] and list(b) == votes[p[1]])
                got_weights[pair].append(list(w))
            return original(a, b, w)

        with mock.patch.object(mi, 'kappa', side_effect=trace):
            got = local.pair_figures(docs, votes)
        for pair in got_weights:
            self.assertEqual(got_weights[pair], weights)
            expected = [original(votes[pair[0]], votes[pair[1]], w) for w in weights]
            kept = [v for v in expected if math.isfinite(v)]
            self.assertEqual(got[pair]['left_out'], 2000 - len(kept))
            np.testing.assert_allclose(got[pair]['interval'], np.quantile(kept, [.025, .975]))


class RunTests(unittest.TestCase):
    def setUp(self):
        from experiments import moves_reader_local as local
        self.local = local
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'reader'
        self.src = self.root / 'moves/zones2-r313'
        self.src.mkdir(parents=True)
        self.server = self.enterContext(FakeServer())
        self.server.standard(self.ok)
        self.record = self.root / 'moves_reader_local.json'
        keys = [('doc-a', 'a'), ('doc-b', 'b')]
        inv = self.root / 'inventory.json'
        inv.write_text(json.dumps({'moves': [{'name': 'shape', 'definition': 'Shapes.', 'not': 'Counts.'}],
                                   'other': 'Other.', 'procedure': ['Shape?']}))
        self.sections = {k: {'sentences': [i]} for i, k in enumerate(keys)}
        f = {'main': keys}
        (self.src / 'freeze.json').write_text(json.dumps(f))
        (self.src / 'results.json').write_text('{}')
        events = [{'key': 'main:moves', 'event': 'outcome', 'section': k, 'provider': p, 'task': 'moves',
                   'chunk': [0, 1], 'labels': ['shape' if (p == 'minimax' or i == 0) else 'other']}
                  for i, k in enumerate(keys) for p in ('minimax', 'deepseek')]
        (self.src / 'main.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in events))
        views = {k: {'heading': 'Invented', 'paragraphs': [{'text': 'A circle.', 'frame': ['A circle.']}]}
                 for k in keys}
        self.enterContext(mock.patch.object(local.mz, '_stage_setup',
                                            return_value=({}, f, self.sections, {'inventory': inv})))
        self.views = views
        self.enterContext(mock.patch.object(local.mz, 'section_views', return_value=views))
        self.enterContext(mock.patch.object(local, 'BASE', self.server.base))
        self.enterContext(mock.patch.object(local, 'EXPECTED', {'sections': 2, 'documents': 2, 'items': 2,
                                                                'both_answered': 2, 'agreed': 1}))
        self.enterContext(mock.patch.object(local, 'INPUTS', {p.name: local.mz.ec.sha256(p)
                                                              for p in self.src.iterdir()}))
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='invented-lease'))

    @staticmethod
    def ok(srv, req):
        return 200, {'choices': [{'message': {'content': '<think>1. bad</think>1. shape'},
                                  'finish_reason': 'stop'}]}, {}

    def prepare(self):
        self.local.freeze(self.root, self.out)
        self.promote()

    def promote(self, **overrides):
        rec = {'gate': 'moves_reader_local', 'freeze_sha256': self.local.mz.ec.sha256(self.out / 'freeze.json'),
               'alias': ALIAS, 'opt_in': 'invented naming', 'metric': 'test', 'threshold': 'test',
               'confirmed_by': 'fixture', 'confirmed_at': '2026-01-01T00:00:00Z', **overrides}
        self.record.write_text(json.dumps(rec))

    def label(self):
        return self.local.label(self.root, self.out, self.root)

    def read(self):
        return self.local.read(self.root, self.out, self.root)

    def events(self):
        path = self.out / 'label.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_freeze_checks_counts_and_inputs_before_writing(self):
        with mock.patch.dict(self.local.EXPECTED, items=3), self.assertRaisesRegex(SystemExit, 'counts'):
            self.local.freeze(self.root, self.out)
        (self.src / 'main.jsonl').write_text('')
        with self.assertRaisesRegex(SystemExit, 'main.jsonl'):
            self.local.freeze(self.root, self.out)
        self.assertFalse((self.out / 'freeze.json').exists())
        self.assertEqual(self.server.srv.requests, [])

    def test_label_and_read_require_confirmed_opt_in_alias_and_frozen_module(self):
        self.local.freeze(self.root, self.out)
        for fn in (self.label, self.read):
            self.record.unlink(missing_ok=True)
            with self.assertRaisesRegex(SystemExit, 'moves_reader_local'):
                fn()
            for fields, reason in [({'opt_in': '  '}, 'opt_in'), ({'alias': 'c2.fake'}, 'alias'),
                                   ({'alias': 'c0.Split-x'}, 'alias'), ({'freeze_sha256': 'x'}, 'freeze')]:
                self.promote(**fields)
                with self.assertRaisesRegex(SystemExit, reason):
                    fn()
            self.promote()
            with mock.patch.object(self.local, 'module_sha256', return_value='changed'):
                with self.assertRaisesRegex(SystemExit, 'module'):
                    fn()
        self.assertEqual(self.server.srv.requests, [])

    def test_occupied_or_unreadable_before_retry_and_resume(self):
        self.prepare()

        def move_card(srv, req):
            self.server.route('GET', '/running', running('c0.occupied'))
            return 200, {'choices': [{'message': {'content': ''}, 'finish_reason': 'length'}]}, {}

        self.server.route('POST', '/v1/chat/completions', move_card)
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.label()
        self.assertEqual([r['event'] for r in self.events()], ['sent', 'attempt'])
        self.server.route('GET', '/running', lambda *_: (503, {}, {}))
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.label()
        self.assertEqual(len(self.events()), 2)
        self.assertEqual(len(self.server.chats), 1)
        self.server.standard(self.ok)
        self.label()
        res = self.read()
        self.assertEqual((res['requests'], res['attempts'], res['length_cuts'], res['failed_jobs']), (3, 3, 1, 0))
        self.assertEqual(res['three_answered'], 2)
        self.assertEqual(res['pairs']['LM']['kappa'], 'not computable')
        with self.assertRaisesRegex(SystemExit, 'results.json'):
            self.read()

    def test_cap_writes_no_done_and_completed_job_is_never_resent(self):
        self.enterContext(mock.patch.object(self.local, 'CAP', 2))
        self.prepare()
        def fail_second(srv, req):
            return self.ok(srv, req) if len(self.server.chats) == 1 else (500, {}, {})
        self.server.route('POST', '/v1/chat/completions', fail_second)
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.label()
        self.assertEqual([r['event'] for r in self.events()], ['sent', 'outcome', 'sent'])
        self.assertTrue(self.label()['capped'])
        self.assertEqual(len(self.server.chats), 2)
        self.assertFalse((self.out / 'done.json').exists())
        with self.assertRaisesRegex(SystemExit, 'outcome'):
            self.read()

    def test_resume_after_transport_error_skips_completed_job(self):
        self.prepare()
        def cutoff(srv, req):
            self.server.route('POST', '/v1/chat/completions', lambda *_: (500, {}, {}))
            return self.ok(srv, req)
        self.server.route('POST', '/v1/chat/completions', cutoff)
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.label()
        self.server.standard(self.ok)
        self.label()
        sent = [r['job'] for r in self.events() if r['event'] == 'sent']
        self.assertEqual(sent, [0, 1, 1])
        self.assertTrue((self.out / 'done.json').exists())

    def test_http_timeout_and_disconnect_are_no_attempt(self):
        self.prepare()
        def disconnect(srv, req):
            raise ConnectionResetError
        client_type = self.local.zrl.Client
        def client(base, env_file):
            return client_type(base, env_file, timeout=.08)

        for route in [lambda *_: (429, {}, {}), lambda *_: ('sleep', .25, {}), disconnect]:
            self.server.route('POST', '/v1/chat/completions', route)
            with mock.patch.object(self.local.zrl, 'Client', side_effect=client), self.assertRaisesRegex(SystemExit, 'waiting'):
                self.label()
        self.assertEqual([r['event'] for r in self.events()], ['sent'] * 3)
        self.assertEqual([r['attempt'] for r in self.events()], [1] * 3)

    def test_prompts_match_minimax_main_jobs_and_freeze_is_once_only(self):
        from experiments import moves_zones as mz
        snapshot, jobs, _ = self.local._rebuild(self.root)
        sections = list(self.sections)
        views = self.views
        inventory = json.loads((self.root / 'inventory.json').read_text())
        prompt = mz._prompts_of(views, inventory, {'rendered': ''})
        originals = mz._make_jobs(views, self.sections, sections, ['minimax'], 'main', tasks=['moves'])
        expected = [prompt(job) for job in originals]
        self.assertEqual([j.prompt for j in jobs], expected)
        self.assertIn('1. A circle.', expected[0])
        self.assertEqual(snapshot['jobs'], 2)
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'freeze.json exists'):
            self.local.freeze(self.root, self.out)
        self.assertEqual(self.server.srv.requests, [])

    def test_exhausted_job_is_unanswered_and_preserves_attempt_counts(self):
        self.prepare()
        self.server.route('POST', '/v1/chat/completions', lambda *_: (200, {'choices': []}, {}))
        self.label()
        res = self.read()
        self.assertEqual((res['requests'], res['attempts'], res['failed_jobs']), (6, 6, 2))
        self.assertEqual(res['three_answered'], 0)
        self.assertEqual(res['unanswered_share'], 1)
        self.assertEqual(res['reading'], 'the local reader does not answer steadily on sentence moves')
        self.assertEqual(res['pairs']['MD']['left_out'], 2000)
        self.assertEqual(res['lease_ids'], ['invented-lease'])

    def test_card_must_be_clear_even_when_the_named_model_is_ready(self):
        self.prepare()
        self.server.route('GET', '/running', lambda *_: (200, {'running': [
            {'model': ALIAS, 'state': 'ready'}, {'model': 'c0.other', 'state': 'ready'}]}, {}))
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.label()
        self.assertEqual(self.events(), [])
        self.assertEqual(self.server.chats, [])

    def test_missing_lease_stops_before_transport(self):
        self.prepare()
        with mock.patch.dict(os.environ, GQ_LEASE=''), self.assertRaisesRegex(SystemExit, 'lease'):
            self.label()
        self.assertEqual(self.server.srv.requests, [])
