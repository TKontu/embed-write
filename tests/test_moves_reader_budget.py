"""MV-19 uses the MV-18 invented population and a loopback-only fake."""
import json
import math
import unittest
import urllib.request
from unittest import mock

from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import preregistration
from tests import test_moves_reader_local as fixtures
from tests.test_zone_reader_local import models, running


ALIAS = 'c0.qwen4-35b-a3b-iq4'


class BudgetTests(unittest.TestCase):
    def setUp(self):
        # Reuse the two-job fixture, including its inputs, expected counts and fake lease.
        self.fixture = fixtures.RunTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.root = self.fixture.root
        self.out = self.root / 'budget'
        self.server = self.fixture.server
        self.enterContext(mock.patch.object(budget._reader, 'BASE', self.server.base))
        self.server.route('GET', '/v1/models', models(ALIAS))
        self.server.route('GET', '/running', running(ALIAS))

    def test_only_the_budget_and_run_identity_differ(self):
        old, jobs, _ = mv18._rebuild(self.root)
        frozen = budget.freeze(self.root, self.out)
        self.assertEqual(frozen, {
            **old, 'row': 'MV-19', 'alias': ALIAS, 'reader_sha256': old['module_sha256'],
            'module_sha256': mv18.mz.ec.sha256(budget.__file__), 'max_tokens': 16384, 'timeout': 900,
        })
        self.assertEqual(budget.OUT, mv18.OUT.with_name('mv19-r313'))
        self.assertEqual((old['cap'], old['seed'], old['draws']), (450, 91000118, 2000))
        self.assertEqual(self.server.srv.requests, [])
        self.assertEqual([j.prompt for j in budget._rebuild(self.root)[1]], [j.prompt for j in jobs])
        self.assertEqual((mv18.zrl.MAX_TOKENS, mv18.zrl.TIMEOUT), (4096, 300))

        old_record = preregistration.require_confirmed('moves_reader_local')
        record = preregistration.require_confirmed('moves_reader_budget')
        for field in ('population', 'inputs_sha256', 'prompts_sha256', 'jobs', 'alias', 'lease_claim',
                      'metric', 'threshold', 'beside', 'consequences', 'limits'):
            with self.subTest(field=field):
                self.assertEqual(record[field], old_record[field])
        self.assertEqual(record['module_sha256'], mv18.mz.ec.sha256(budget.__file__))
        self.assertEqual(record['alias'], ALIAS)
        self.assertIn('D-074', record['opt_in'])
        self.assertEqual(record['population']['items'], 733)
        self.assertEqual(record['population']['both_answered'], 654)
        self.assertEqual(record['population']['agreed'], 284)
        self.assertEqual(record['jobs'], 161)
        for unanswered, lm, ld in (
            (math.nextafter(.1, 1), (.55, .4), (.55, .4)),
            (.1, (.55, .4), (0, 0)),
            (.1, (0, 0), (.55, .4)),
            (0, (math.nextafter(.55, 0), .4), (.4, 0)),
            (0, (.55, math.nextafter(.4, 0)), (.4, 0)),
            (0, (math.nextafter(.4, 0), 0), (.3, 0)),
            (0, (.4, 0), (None, None)),
        ):
            self.assertEqual(budget._reader.reading(unanswered, lm, ld), mv18.reading(unanswered, lm, ld))
        self.assertEqual(budget._reader.zrl.SENDABLE, mv18.zrl.SENDABLE)
        self.assertEqual(budget._reader.zrl.CARD, mv18.zrl.CARD)

    def confirm_fixture(self, alias=ALIAS):
        record = dict(gate='moves_reader_budget', alias=alias, opt_in='D-074 (invented fixture)',
                      freeze_sha256=mv18.mz.ec.sha256(self.out / 'freeze.json'),
                      confirmed_at='2026-12-11T00:00:00Z', confirmed_by='fixture',
                      metric='synthetic', threshold='synthetic')
        (self.root / 'moves_reader_budget.json').write_text(json.dumps(record))

    def test_label_sends_16384_tokens_with_a_900_second_timeout(self):
        budget.freeze(self.root, self.out)
        self.confirm_fixture()
        self.server.route('GET', '/running', running('c0.occupied'))
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            budget.label(self.root, self.out, self.root)
        self.assertEqual(self.server.chats, [])
        self.server.route('GET', '/running', running(ALIAS))
        open_url = urllib.request.OpenerDirector.open
        with mock.patch.object(urllib.request.OpenerDirector, 'open', autospec=True, side_effect=open_url) as opened:
            budget.label(self.root, self.out, self.root)
        self.assertEqual([call.kwargs['timeout'] for call in opened.call_args_list], [900] * 6)

        _, jobs, _ = mv18._rebuild(self.root)
        self.assertEqual([r['body'] for r in self.server.chats], [
            {'model': ALIAS, 'temperature': 0, 'max_tokens': 16384, 'presence_penalty': 0,
             'messages': [{'role': 'user', 'content': job.prompt}]} for job in jobs])
        self.assertEqual([r['path'] for r in self.server.srv.requests],
                         ['/v1/models', '/running'] + ['/v1/models', '/running', '/v1/chat/completions'] * 2)
        result = budget.read(self.root, self.out, self.root)
        self.assertEqual(result['row'], 'MV-19')
        self.assertEqual(json.loads((self.out / 'results.json').read_text()), result)
        self.assertEqual(result['requests'], 2)

    def test_another_c0_alias_cannot_use_the_record(self):
        budget.freeze(self.root, self.out)
        self.confirm_fixture(alias='c0.other')
        with self.assertRaisesRegex(SystemExit, 'alias'):
            budget.label(self.root, self.out, self.root)
        self.assertEqual(self.server.srv.requests, [])

    def test_confirmed_freeze_pins_both_modules_before_transport(self):
        budget.freeze(self.root, self.out)
        self.confirm_fixture()
        for module in (mv18, budget._reader):
            with self.subTest(module=module), mock.patch.object(module, 'module_sha256', return_value='changed'):
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    budget.label(self.root, self.out, self.root)
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    budget.read(self.root, self.out, self.root)
        self.assertEqual(self.server.srv.requests, [])
