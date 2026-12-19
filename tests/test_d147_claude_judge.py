"""Offline tests for experiments.d147_claude_judge (MV-133 Step 1). Invented text only; no request leaves a test.

The invented world, its private document and its attacks are those of MV-132's tests."""
from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import socket
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

from experiments import d132_definition_round as d132
from experiments import d138_outside_judges as oj
from experiments import d147_claude_judge as exp
from tests import test_d138_outside_judges as base

ROLES, right, target = d132.ROLES, base.right, base.target
KEY = 'claude-test-key-0123456789'
OTHER = 'sk-other-name-9876543210'
SONNET, HAIKU = 'claude-sonnet-5-5', 'claude-haiku-5-5'
ADMISSION = 16 + 84 * 3 + base.World.REPEAT * 6


class Kill(BaseException):
    pass


class Net:
    """Stands where the network is, in the form of the Messages API. Caches an equal prompt that follows at once."""

    def __init__(self, answer=None, *, fail=None, tokens=0.25):
        self.answer, self.fail = answer or (lambda judge, prompt, k: right(prompt)), fail or (lambda judge, prompt, k: None)
        self.tokens, self.sent, self.count, self.last, self.lock = tokens, [], {}, {}, threading.Lock()

    def open(self, opener, request, data=None, timeout=None):
        body = json.loads(request.data)
        judge, prompt = {SONNET: 'sonnet', HAIKU: 'haiku'}[body['model']], body['messages'][0]['content']
        with self.lock:
            self.sent.append((judge, body, dict(request.header_items()), request.full_url))
            k = self.count[judge, prompt] = self.count.get((judge, prompt), 0) + 1
            hit, self.last[judge] = self.last.get(judge) == prompt, prompt
        bad = self.fail(judge, prompt, k)
        if isinstance(bad, BaseException):
            raise bad
        if isinstance(bad, bytes):
            return base.Reply(bad)
        n = int(len(prompt.encode()) * self.tokens)
        data = dict(id='msg_1', type='message', role='assistant', model=body['model'], stop_reason='end_turn', stop_details=None,
                    content=[dict(type='text', text=self.answer(judge, prompt, k))], usage=dict(
                        input_tokens=3, cache_creation_input_tokens=0 if hit else n, cache_read_input_tokens=n if hit else 0,
                        output_tokens=9))
        return base.Reply(json.dumps({**data, **(bad or {})}).encode())

    def prompts(self, judge=None):
        return [b['messages'][0]['content'] for j, b, *_ in self.sent if judge in (None, j)]


def http_error(code, kind='error', wait=None, message='no', **details):
    body = json.dumps({'type': 'error', 'error': {'type': kind, 'message': message, 'details': details}}).encode()
    return urllib.error.HTTPError('https://x', code, 'no', {'Retry-After': wait} if wait else {}, io.BytesIO(body))


REFUSAL = dict(content=[], stop_reason='refusal', stop_details=dict(type='refusal', category='bio', explanation='No.'),
               usage=dict(input_tokens=50, output_tokens=0))
CUT = dict(content=[dict(type='text', text='1: ')], stop_reason='max_tokens')


class World(base.World):
    """MV-132's invented world with its own commands as ``old``, and MV-133 beside it. Sockets are blocked."""

    def setUp(self):
        super().setUp()
        root = self.paths.out.parent
        self.mine = exp.Paths(**{f.name: getattr(self.paths, f.name) for f in dataclasses.fields(oj.Paths)}
                              | dict(out=root / 'mv133', record=root / 'record-133.json'),
                              ledger=root / 'key' / 'ledger.jsonl', mv132=self.paths)
        with self.paths.env_file.open('a') as f:
            f.write(f'CLAUDE_JUDGE_API_KEY={KEY}\n')
        patch = mock.patch.object(exp, 'PATHS', self.mine)
        patch.start()
        self.addCleanup(patch.stop)
        for name in ('CLAUDE_JUDGE_API_KEY', 'ANTHROPIC_API_KEY'):
            os.environ.pop(name, None)

    old = base.World.command

    def command(self, name, *args, net=None):
        screen, net = io.StringIO(), net or Net()
        with mock.patch.object(urllib.request.OpenerDirector, 'open', lambda o, r, data=None, timeout=None: net.open(
                o, r, data, timeout)), contextlib.redirect_stdout(screen):
            exp.main([name, *args])
        self.screen = screen.getvalue()
        return json.loads(self.screen)

    def freeze(self):
        if not self.paths.record.exists():
            self.old('freeze')
        return self.command('freeze')

    def admit(self, net=None, close=()):
        self.command('admission', '--allow-cloud', net=net)
        return self.command('score-admission', *close)

    def ready(self, **decision):
        self.freeze()
        self.admit()
        self.local_round(**decision)

    def panel(self, net=None):
        """The whole of MV-132 by its own commands."""
        self.old('admission', '--allow-cloud', net=net)
        if self.old('score-admission')['judges']:
            self.old('use-one', '--allow-cloud', net=net)
            self.old('use-two', '--allow-cloud', net=net)
            self.old('score-uses')

    def results(self):
        return json.loads((self.mine.out / 'results.json').read_text())

    def stored(self, folder=None):
        folder = folder or self.mine.out
        return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob('*') if p.is_file()}

    def lines(self):
        return [json.loads(x) for x in self.mine.ledger.read_text().splitlines()]

    def spend_elsewhere(self, usd, row='MV-200'):
        exp.KeyLedger(self.mine.ledger, row, {('x', HAIKU): 1000.0}).reserve(usd, 'x', HAIKU)


# --- settings ------------------------------------------------------------------------------------------------------

class Settings(unittest.TestCase):
    def test_two_ids_with_dated_prices_settings_and_sources(self):
        self.assertEqual({j: x['model'] for j, x in exp.JUDGES.items()}, {'sonnet': SONNET, 'haiku': HAIKU})
        self.assertEqual(exp.ALLOWED, (SONNET, HAIKU))
        self.assertEqual(exp.JUDGES['sonnet']['usd'], dict(input=2.00, write=2.50, hit=0.10, output=10.00))
        self.assertEqual(exp.JUDGES['haiku']['usd'], dict(input=0.10, write=0.125, hit=0.01, output=0.50))
        self.assertEqual([x['thinking'] for x in exp.JUDGES.values()], [{'type': 'between_tools'}, {'type': 'disabled'}])
        self.assertTrue(all(x['says'] and x['open'] for x in exp.JUDGES.values()))
        self.assertTrue(all(x.startswith('https://platform.claude.com/docs/') for x in exp.SOURCES))
        self.assertEqual((exp.LOOKED_UP, exp.KEY_USD, exp.CAP_TIMES, exp.BLOCKED_USD), ('2026-12-19', 100.0, 3.0, 70.0))

    def test_the_real_places(self):
        its = exp.Paths()
        self.assertEqual(str(its.ledger), '/work/embed-write/output/claude-judge/ledger.jsonl')
        self.assertEqual(str(its.out), '/work/embed-write/output/moves/mv133-r313')
        self.assertEqual(str(its.env_file), '/work/embed-write/.env')
        self.assertEqual(its.mv132, oj.Paths())

    def test_the_tracked_record(self):
        held = json.loads(exp.Paths().record.read_text())
        its = held['budget']
        self.assertLessEqual(its['row_estimate_usd'], 70)
        self.assertEqual({p: {j: x['requests'] for j, x in its[p].items()} for p in exp.PHASES}, {
            'admission': dict(sonnet=628, haiku=628), 'one': dict(sonnet=1800), 'two': dict(sonnet=240)})
        old = exp.Paths().mv132.record
        self.assertEqual(held['mv132']['record_sha256'], hashlib.sha256(old.read_bytes()).hexdigest())
        self.assertEqual(held['mv132']['plan_sha256'], json.loads(old.read_text())['sample']['plan_sha256'])
        for who in ('Claude Opus', 'candidate wordings', 'not independent'):
            self.assertIn(who, held['independence'])
        self.assertEqual((held['requests_sent'], held['cloud_spend_usd'], held['step2_run']), (0, 0.0, False))


# --- the key -------------------------------------------------------------------------------------------------------

class Key(World):
    def test_a_missing_key_is_refused_whatever_stands_under_other_names(self):
        self.freeze()
        for text in ('', f'ANTHROPIC_API_KEY={OTHER}\n', 'CLAUDE_JUDGE_API_KEY=\n', 'CLAUDE_JUDGE_API_KEY=two words\n'):
            self.paths.env_file.write_text(text)
            net = Net()
            with mock.patch.dict(os.environ, {'ANTHROPIC_API_KEY': OTHER, 'CLAUDE_JUDGE_API_KEY': OTHER}):
                with self.assertRaises(SystemExit) as caught:
                    self.command('admission', '--allow-cloud', net=net)
            self.assertIn('CLAUDE_JUDGE_API_KEY', str(caught.exception))
            self.assertNotIn(OTHER, str(caught.exception))
            self.assertNotIn('two words', str(caught.exception))
            self.assertEqual((net.sent, self.mine.ledger.exists()), ([], False))

    def test_the_key_comes_from_the_file_also_if_the_environment_holds_another(self):
        with mock.patch.dict(os.environ, {'ANTHROPIC_API_KEY': OTHER, 'CLAUDE_JUDGE_API_KEY': OTHER}):
            self.assertEqual(exp.load_key(self.paths.env_file), KEY)
        self.paths.env_file.write_text(f'ANTHROPIC_API_KEY={OTHER}\nexport CLAUDE_JUDGE_API_KEY="{KEY}"\n')
        self.assertEqual(exp.load_key(self.paths.env_file), KEY)

    def test_the_code_never_names_the_other_key_and_never_touches_the_environment(self):
        source = inspect.getsource(exp)
        self.assertNotIn('ANTHROPIC_API_KEY', source)
        names = {getattr(n, 'attr', getattr(n, 'id', '')) for n in ast.walk(ast.parse(source))}
        self.assertFalse(names & {'environ', 'getenv', 'putenv', 'load_keys', '_load_api_key', 'subprocess'})

    def test_it_goes_into_one_header_and_nowhere_else(self):
        self.freeze()
        kept, net = dict(os.environ), Net(lambda *a: f'1: {KEY}', fail=lambda j, p, k: dict(model=KEY) if k == 2 else None)
        self.admit(net)
        for _, body, headers, url in net.sent:
            self.assertEqual([k for k, v in headers.items() if KEY in v], ['X-api-key'])
            self.assertNotIn(KEY, json.dumps(body) + url)
            self.assertNotIn('Authorization', headers)
        self.assertEqual(dict(os.environ), kept)
        for data in (*self.stored().values(), self.mine.ledger.read_bytes(), self.mine.record.read_bytes(), self.screen.encode()):
            self.assertNotIn(KEY.encode(), data)


# --- the client ----------------------------------------------------------------------------------------------------

class Client(World):
    def client(self, caps=None):
        self.ledger = exp.KeyLedger(self.mine.ledger, exp.ROW, caps or {('admission', m): 50.0 for m in exp.ALLOWED})
        return exp.Claude(oj.build_gate(self.mine, d132.build_arms()), self.ledger, self.mine, allow_cloud=True)

    def prompt(self):
        return oj.judge_prompt('C', self.sections[1], 3, d132.build_arms())

    def ask(self, net, judge='sonnet', client=None, prompt=None):
        with mock.patch.object(urllib.request.OpenerDirector, 'open', lambda o, r, data=None, timeout=None: net.open(o, r)):
            return (client or self.client()).ask(judge, 'admission', prompt or self.prompt())

    def test_the_request_holds_the_frozen_settings_one_message_and_nothing_more(self):
        for judge, x in exp.JUDGES.items():
            net = Net()
            got = self.ask(net, judge)
            (_, body, headers, url), = net.sent
            self.assertEqual(body, dict(model=x['model'], max_tokens=1024, thinking=x['thinking'], cache_control={'type': 'ephemeral'},
                                        messages=[dict(role='user', content=self.prompt())]))
            self.assertEqual((url, headers['Anthropic-version']), ('https://api.anthropic.com/v1/messages', '2026-10-21'))
            self.assertNotIn('embed', json.dumps(headers).lower())
            self.assertEqual((got['model'], got['finish_reason'], got['error']), (x['model'], 'end_turn', None))

    def test_any_other_id_is_refused_where_the_request_is_sent(self):
        for wrong in ('claude-opus-5-5', 'claude-sonnet-5', 'claude-sonnet-5-5-20260928', '', None):
            net, changed = Net(), copy.deepcopy(exp.JUDGES)
            changed['sonnet']['model'] = wrong
            with mock.patch.object(exp, 'JUDGES', changed), self.assertRaises(oj.Refused):
                self.ask(net, client=self.client({('admission', wrong): 50.0}))
            self.assertEqual((net.sent, self.ledger.spent), ([], 0))
        self.assertEqual(inspect.getsource(exp).count('opener.open('), 1)

    def test_no_request_without_the_flag(self):
        with self.assertRaises(SystemExit):
            exp.Claude(None, None, self.mine, allow_cloud=False)
        self.freeze()
        for name in ('admission', 'use-one', 'use-two'):
            with self.assertRaises(SystemExit):
                self.command(name)
        with oj.local_only(), self.assertRaises(oj.Refused):
            self.client()

    def test_redirects_proxies_and_other_hosts_are_refused(self):
        with mock.patch.dict(os.environ, {'https_proxy': 'http://elsewhere.example:1'}):
            handlers = self.client().opener.handlers
        self.assertFalse([h for h in handlers if isinstance(h, urllib.request.ProxyHandler) and h.proxies])
        (redirect,) = [h for h in handlers if isinstance(h, urllib.request.HTTPRedirectHandler)]
        with self.assertRaises(ValueError):
            redirect.redirect_request(None, None, 302, '', {}, 'https://elsewhere.example')
        net = Net()
        with mock.patch.object(exp, 'URL', 'https://elsewhere.example/v1/messages'), self.assertRaises(Exception):
            self.ask(net)
        self.assertEqual((net.sent, self.ledger.spent), ([], 0))

    # D-149: each way in which a reply becomes an error, and whether it is the model's fault or ours.
    SAID = dict(type='text', text='1: ' + ROLES[0])

    @staticmethod
    def thought(n):
        return dict(usage=dict(input_tokens=1, output_tokens=9, output_tokens_details=dict(thinking_tokens=n)))

    def test_every_way_in_which_a_reply_is_no_answer_and_whose_fault_it_is(self):
        said = self.SAID
        for bad, error, ours in (
                (CUT, 'cut', True), (CUT | dict(content=[]), 'cut', True),
                (dict(stop_reason='stop_sequence'), 'other stop', True), (dict(stop_reason='tool_use'), 'other stop', True),
                (dict(stop_reason='pause_turn'), 'other stop', True), (dict(stop_reason=None), 'other stop', True),
                (dict(stop_reason='model_context_window_exceeded'), 'other stop', True),
                (b'<html>', 'unreadable', True), (b'[]', 'unreadable', True), (dict(content=None), 'unreadable', True),
                (dict(content=[dict(type='thinking', thinking='Let me see.'), said]), 'thinking', True),
                (dict(content=[dict(type='redacted_thinking', data='x'), said]), 'thinking', True),
                (dict(content=[dict(type='text', text=f'<think>Hm.</think>1: {ROLES[0]}')]), 'thinking', True),
                (self.thought(5), 'thinking', True),
                (dict(content=[]), 'empty', False), (dict(content=[dict(type='text', text=' ')]), 'empty', False),
                (REFUSAL, 'refusal', False), (dict(stop_reason='refusal', stop_details=None, content=[said]), 'refusal', False),
                (http_error(400), 'http 400', True), (http_error(413), 'http 413', True)):
            with self.subTest(f'{error}: {bad}'):
                got = self.ask(Net(fail=lambda *a: bad))
                self.assertEqual((got['text'], got['error']), (None, error))
                self.assertEqual(got['final'], error == 'refusal' or error.startswith('http'))
                self.assertIs(exp.technical(error), ours)
        self.assertIs(exp.technical(None), False)  # a whole reply without a plain label is the model's
        self.assertEqual(self.ask(Net(fail=lambda *a: REFUSAL))['category'], 'bio')

    def test_what_looks_odd_but_is_a_good_reply(self):
        said = self.SAID
        for odd, count in ((dict(content=[dict(type='thinking', thinking='', signature='x'), said]), None),
                           (dict(content=[dict(type='redacted_thinking', data=''), said]), None),
                           (dict(content=[dict(type='text', text='1: '), dict(type='text', text=ROLES[0])]), None),
                           (dict(content=[dict(type='something_new'), said]), None), (dict(model='claude-sonnet-x'), None),
                           (dict(usage=None), None), (self.thought(0), 0), (self.thought(1), 1), (self.thought(4), 4)):
            with self.subTest(str(odd)):
                self.mine.ledger.unlink(missing_ok=True)
                got = self.ask(Net(fail=lambda *a: odd))
                self.assertIsNotNone(oj.parse_role(got['text']))
                self.assertEqual((got['error'], got['thinking_tokens'], self.lines()[-1].get('thinking_tokens')), (None, count, count))

    def test_replies_longer_than_128_tokens_and_with_thinking_tokens_are_counted(self):
        for n, details in ((128, {}), (129, {}), (1024, dict(output_tokens_details=dict(thinking_tokens=3)))):
            got = self.ask(Net(fail=lambda *a: dict(usage=dict(input_tokens=1, output_tokens=n, **details))))
            self.assertIsNotNone(got['text'])
        its = exp.money(self.mine)['tokens']['sonnet']
        self.assertEqual((its['longer_than_128'], its['with_thinking_tokens']), (2, 1))

    def test_reserved_at_the_worst_case_before_it_is_sent_and_settled_at_the_reported_tokens(self):
        for judge, x in exp.JUDGES.items():
            self.mine.ledger.unlink(missing_ok=True)
            seen, usd = [], x['usd']
            net = Net(fail=lambda *a: seen.append(self.lines()) or dict(usage=dict(
                input_tokens=100, cache_creation_input_tokens=2000, cache_read_input_tokens=700, output_tokens=9)))
            size = self.ask(net, judge)['prompt_bytes']
            (reserved,), settled = seen[0], self.lines()[-1]
            self.assertEqual((reserved['event'], reserved['row'], reserved['model'], reserved['phase']),
                             ('reserve', 'MV-133', x['model'], 'admission'))
            self.assertGreaterEqual(reserved['usd'], (size * usd['write'] + 1024 * usd['output']) / 1e6)  # a token a byte
            want = (100 * usd['input'] + 2000 * usd['write'] + 700 * usd['hit'] + 9 * usd['output']) / 1e6
            self.assertAlmostEqual(self.ledger.spent, want)
            self.assertEqual([settled[k] for k in exp.COUNTS], [100, 2000, 700, 9])

    def test_what_stays_reserved_and_what_is_given_back(self):
        for bad, kept in ((TimeoutError(), 5), (http_error(500), 5), (http_error(402), 0), (http_error(400), 0), (http_error(529), 0),
                          (socket.gaierror(), 0), (dict(usage=None), 1), (REFUSAL, 0)):
            with self.subTest(repr(bad)):
                self.mine.ledger.unlink(missing_ok=True)
                with contextlib.suppress(oj.Stopped):
                    self.ask(Net(fail=lambda *a: bad))
                self.assertAlmostEqual(self.ledger.spent / exp.worst_usd('sonnet', len(self.prompt().encode())), kept, places=1)

    def test_429_and_529_are_waited_out_for_nothing_and_stop_after_an_hour(self):
        for code, count in ((429, 'http_429'), (529, 'http_529')):
            for wait, want in ((None, [10, 20, 30, 40, 50, 60, 60]), ('45', [45, 45, 45, 45, 50, 60, 60])):
                self.mine.ledger.unlink(missing_ok=True)
                exp.time.sleep.reset_mock()
                got = self.ask(Net(fail=lambda j, p, k: http_error(code, wait=wait) if k <= 20 else None))
                self.assertIsNotNone(got['text'])
                self.assertEqual([c.args[0] for c in exp.time.sleep.call_args_list][:7], want)
                self.assertLess(self.ledger.spent, 0.05)
                self.assertEqual(exp.money(self.mine)['tokens']['sonnet'][count], 20)
            exp.time.sleep.reset_mock()
            with self.assertRaisesRegex(oj.Stopped, f'provider: http {code}'):
                self.ask(Net(fail=lambda *a: http_error(code)))
            self.assertTrue(3000 < sum(c.args[0] for c in exp.time.sleep.call_args_list) <= 3600)
        exp.time.sleep.reset_mock()
        with self.assertRaises(oj.Stopped):
            self.ask(Net(fail=lambda *a: http_error(429, wait='90000')))
        self.assertLessEqual(sum(c.args[0] for c in exp.time.sleep.call_args_list), 3600)

    def test_a_spend_limit_of_the_account_is_a_stop_at_once(self):
        for bad in (http_error(429, 'rate_limit_error', error_code='enforced_spend_limit_reached'),
                    http_error(400, 'invalid_request_error', message='You have reached your specified API usage limits. You will'),
                    http_error(401), http_error(402), http_error(403), http_error(404)):
            net = Net(fail=lambda *a: bad)
            with self.assertRaisesRegex(oj.Stopped, 'provider: http 4'):
                self.ask(net)
            self.assertEqual((len(net.sent), self.ledger.spent), (1, 0))

    def test_an_error_of_the_provider_is_never_an_answer_and_a_bad_request_is(self):
        net = Net(fail=lambda j, p, k: http_error(503) if k < 4 else None)
        self.assertIsNotNone(self.ask(net)['text'])
        for bad in (http_error(500), ConnectionResetError()):
            net = Net(fail=lambda *a: bad)
            with self.assertRaises(oj.Stopped):
                self.ask(net)
            self.assertEqual(len(net.sent), exp.BROKEN)
        client = self.client()
        for _ in range(oj.DEAD_IN_A_ROW - 1):
            got = self.ask(Net(fail=lambda *a: http_error(400)), client=client)
            self.assertEqual((got['error'], got['final']), ('http 400', True))
        with self.assertRaises(oj.Stopped):
            self.ask(Net(fail=lambda *a: http_error(400)), client=client)


# --- one ledger for the key ----------------------------------------------------------------------------------------

class Ledger(World):
    def ledger(self, row='MV-133', cap=1000.0):
        return exp.KeyLedger(self.mine.ledger, row, {('a', SONNET): cap, ('a', HAIKU): cap, ('b', SONNET): cap})

    def test_the_hundred_dollars_count_every_row_and_the_stop_of_a_phase_only_its_own(self):
        self.ledger('MV-200').reserve(60.0, 'a', SONNET)
        mine = self.ledger(cap=30.0)
        mine.reserve(25.0, 'a', SONNET)
        with self.assertRaises(oj.OutOfMoney):
            mine.reserve(6.0, 'a', SONNET)
        mine.reserve(6.0, 'b', SONNET)
        mine.reserve(6.0, 'a', HAIKU)
        mine.reserve(3.0, 'b', SONNET)  # 100.00 exactly
        with self.assertRaisesRegex(oj.Stopped, '100 USD'):
            mine.reserve(0.01, 'b', SONNET)
        self.assertAlmostEqual(self.ledger().spent, 100.0)
        with self.assertRaises(KeyError):  # a phase without a frozen stop sends nothing
            self.ledger().reserve(0.0, 'c', SONNET)

    def test_many_writers_at_once_never_pass_the_stop(self):
        refused = []

        def spend(row):
            its = self.ledger(row)
            for _ in range(30):
                try:
                    its.settle(its.reserve(2.0, 'a', SONNET), 1.0)
                except oj.Stopped:
                    refused.append(row)
        threads = [threading.Thread(target=spend, args=(f'MV-{i}',)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        end = self.ledger()
        self.assertTrue(98.0 < end.spent <= 100.0)
        self.assertEqual(len(end.amounts) + len(refused), 150)
        self.assertEqual(len({r['id'] for r in self.lines() if r['event'] == 'reserve'}), len(end.amounts))

    def test_a_kill_keeps_the_reservation_and_a_damaged_ledger_is_refused(self):
        a = self.ledger()
        a.reserve(2.0, 'a', SONNET)
        with self.mine.ledger.open('a') as f:
            f.write('{"event": "settle", "id": 1, "us')
        with self.assertWarnsRegex(UserWarning, 'ledger.jsonl'):
            b = self.ledger()
        self.assertEqual(b.spent, 2.0)
        b.settle(1, 0.5)
        self.assertEqual((self.ledger().spent, a.reserve(1.0, 'a', SONNET)), (0.5, 2))  # the first writer sees the second
        good = self.mine.ledger.read_bytes()
        for bad in (b'no json\n', b'{"event": "settle", "id": 99, "usd": 0.0, "row": "x", "phase": "a", "model": "m"}\n',
                    good.splitlines()[0] + b'\n', good.splitlines()[0].replace(b'"id": 1', b'"id": 7').replace(b'2.0', b'-5.0') + b'\n',
                    good.splitlines()[0].replace(b'"id": 1', b'"id": 7').replace(b'2.0', b'NaN') + b'\n'):
            self.mine.ledger.write_bytes(good + bad)
            with self.assertRaisesRegex(SystemExit, 'ledger'):
                self.ledger()
        self.mine.ledger.write_bytes(b'')
        with self.assertRaisesRegex(SystemExit, 'shorter'):
            a.reserve(1.0, 'a', SONNET)

    def test_a_bill_above_its_reservation_is_written_and_stops(self):
        a = self.ledger()
        with self.assertRaises(oj.OutOfMoney):
            a.settle(a.reserve(1.0, 'a', SONNET), 1.5)
        self.assertEqual(self.ledger().spent, 1.5)

    def test_a_ledger_that_is_gone_while_answers_exist_is_refused(self):
        self.freeze()
        self.admit()
        self.mine.ledger.unlink()
        net = Net()
        with self.assertRaisesRegex(SystemExit, 'ledger'):
            self.command('use-one', '--allow-cloud', net=net)
        self.assertEqual(net.sent, [])


# --- private text: MV-132's attacks against this client ---------------------------------------------------------------

class PrivateText(Client):
    planted = base.PrivateText.planted

    def test_a_forged_prompt_sends_nothing_and_reserves_nothing(self):
        good, arms, net = self.prompt(), d132.build_arms(), Net()
        forged = [oj.judge_prompt('C', row, 0, arms) for row in self.planted().values() if 'secret' in row['doc']]
        forged += [oj.judge_prompt('C', self.planted()['one private paragraph'], 0, arms),
                   good.replace(target(good), base.PRIVATE), good + base.PRIVATE, base.PRIVATE + good,
                   good.replace('Reply with one line', base.PRIVATE + ' Reply with one line'), base.PRIVATE]
        for judge in exp.JUDGES:
            for prompt in forged:
                with self.assertRaises(oj.Refused):
                    self.ask(net, judge, prompt=prompt)
                self.assertEqual((net.sent, self.ledger.spent), ([], 0))
            self.assertIsNotNone(self.ask(Net(), judge)['text'])
            self.mine.ledger.unlink()

    def test_a_planted_row_or_a_changed_private_file_stops_every_command_with_no_byte_sent(self):
        self.ready()
        (self.mine.out / 'admission.json').rename(self.mine.out / 'kept')
        before, kept = self.stored(), self.rows
        files = {n: (self.mv127 / n).read_bytes() for n in oj.GUARD_FILES}
        worlds = {name: lambda row=row: (setattr(self, 'rows', [*kept, row]), self.write_rows())
                  for name, row in self.planted().items() if name != 'private'}
        worlds |= {f'{n} {what}': lambda n=n, data=data: (self.mv127 / n).unlink() if data is None else (self.mv127 / n).write_bytes(data)
                   for n in files for what, data in (('missing', None), ('altered', files[n] + b'{}\n'))}
        for name, change in worlds.items():
            with self.subTest(name):
                change()
                net = Net()
                for verify in (contextlib.nullcontext(), mock.patch.object(exp, 'verify_freeze')):  # each guard by itself
                    with verify, contextlib.suppress(oj.Refused, SystemExit, FileNotFoundError):
                        if name in self.planted():
                            oj.public_rows(d132.load_rows(self.mv127 / 'round-1.jsonl'), oj.Public(self.paths.public))
                        self.command('admission', '--allow-cloud', net=net)
                        self.fail('not refused')
                self.assertEqual(net.sent, [])
                self.rows = kept
                self.write_rows()
                self.assertEqual(self.stored(), before)

    def test_an_instruction_with_a_private_sentence_of_any_section_sends_nothing(self):
        self.ready()
        before = self.stored(), self.mine.ledger.read_bytes()
        for private in (base.PRIVATE, base.PRIVATE_2, base.PRIVATE_3):
            arms, net = d132.build_arms(), Net()
            arms['C']['roles'][0]['definition'] += ' ' + private
            with mock.patch.object(d132, 'build_arms', return_value=arms), mock.patch.object(exp, 'verify_freeze'):
                for name in ('use-one', 'use-two'):
                    with self.assertRaises(oj.Refused):
                        self.command(name, '--allow-cloud', net=net)
            self.assertEqual(net.sent, [])
        after = self.stored()
        after.pop('use-two.json', None)
        self.assertEqual((after, self.mine.ledger.read_bytes()), before)

    def test_nothing_private_leaves_in_the_whole_of_step_2(self):
        self.freeze()
        net = Net()
        self.admit(net)
        self.local_round()
        self.command('use-one', '--allow-cloud', net=net)
        self.command('use-two', '--allow-cloud', net=net)
        blob = json.dumps([b for _, b, *_ in net.sent])
        self.assertEqual(len(net.sent), 2 * ADMISSION + 9 * self.ONE + 6 * self.PAIRS)
        for word in ('Zebra', 'Hidden line', 'secret-doc', 'Secret', 'embed-write', 'MV-1'):
            self.assertNotIn(word, blob)
        self.assertIsNone(re.search(r'claude|sonnet|haiku|anthropic', ' '.join(net.prompts()), re.I))


# --- the same prompts as MV-132 --------------------------------------------------------------------------------------

class Prompts(World):
    def test_every_finished_prompt_and_its_order_are_those_of_mv132(self):
        self.freeze()
        self.local_round()
        old, new = base.Net(), Net()
        self.panel(old)
        self.admit(new)
        for name in ('use-one', 'use-two'):
            self.command(name, '--allow-cloud', net=new)
        want = [hashlib.sha256(p.encode()).hexdigest() for p in old.prompts('deepseek')]
        got = [hashlib.sha256(p.encode()).hexdigest() for p in new.prompts('sonnet')]
        self.assertEqual(got, want)
        self.assertEqual(new.prompts('haiku'), old.prompts('deepseek')[:ADMISSION])
        held = json.loads(self.mine.record.read_text())['prompts_sha256']
        self.assertEqual(held['admission'], exp.joint_sha(old.prompts('kimi')[:ADMISSION]))
        self.assertEqual(held['one'], exp.joint_sha(old.prompts('kimi')[ADMISSION:ADMISSION + 9 * self.ONE]))
        self.assertEqual((self.mine.out / 'plan.json').read_bytes(), (self.paths.out / 'plan.json').read_bytes())


# --- the freeze ----------------------------------------------------------------------------------------------------

class Freeze(World):
    def test_a_second_freeze_is_byte_identical_sends_nothing_and_verify_holds(self):
        net = Net()
        self.freeze()
        first = self.stored(), self.mine.record.read_bytes()
        self.command('freeze', net=net)
        self.assertEqual((self.stored(), self.mine.record.read_bytes()), first)
        self.assertTrue(self.command('verify-freeze', net=net)['ok'])
        self.assertEqual((net.sent, list(first[0]), self.mine.ledger.parent.exists()), ([], ['plan.json'], False))

    def test_it_refuses_a_change_here_or_in_mv132_and_a_freeze_after_a_run(self):
        self.freeze()
        with mock.patch.object(exp, 'KEY_USD', 200.0), self.assertRaises(SystemExit):
            self.command('verify-freeze')
        for path in (self.paths.record, self.paths.out / 'plan.json', self.mine.out / 'plan.json', self.mine.record):
            held = path.read_bytes()
            path.write_bytes(held + b' ')
            with self.assertRaises(SystemExit):
                self.command('verify-freeze')
            path.write_bytes(held)
        self.command('admission', '--allow-cloud')
        with self.assertRaisesRegex(SystemExit, 'a run exists'):
            self.command('freeze')

    def test_an_estimate_above_the_limit_is_refused(self):
        self.old('freeze')
        with mock.patch.object(exp, 'BLOCKED_USD', 0.01), self.assertRaisesRegex(SystemExit, 'estimate'):
            self.command('freeze')
        with mock.patch.object(exp, 'LONGEST_BYTES', 100), self.assertRaisesRegex(SystemExit, 'longest'):
            self.command('freeze')  # Haiku's higher price begins at 100,000 tokens

    def test_the_record_holds_no_text_no_document_and_names_its_stops(self):
        self.freeze()
        text = self.mine.record.read_text()
        for s in (*self.sections, base._private_row()):
            self.assertNotIn(s['doc'], text)
            self.assertFalse(set(oj.d114._word_ngrams(' '.join(d132._frames(s)))) & set(oj.d114._word_ngrams(text)))
        its = json.loads(text)['budget']
        self.assertEqual(its['key_stop_usd'], 100.0)
        for phase in exp.PHASES:
            for x in its[phase].values():
                self.assertAlmostEqual(x['cap_usd'], 3 * x['estimate_usd'], places=3)
        self.assertLess(its['if_the_cache_works_usd'], its['row_estimate_usd'])
        self.assertLess(its['largest_reservation_usd'], 1)
        self.assertGreater(its['all_reservations_usd'], its['row_estimate_usd'])
        self.assertEqual(json.loads(text)['max_reply_tokens'], 1024)
        self.assertIn('D-149', json.loads(text)['decision'])
        self.assertLess(its['row_estimate_usd'], its['if_the_cache_never_hits_usd'])

    def test_the_commands_name_their_condition_its_check_and_a_lease(self):
        its = exp.step2_commands()
        self.assertEqual([re.search(r'd147_claude_judge (\S+)', x['command'])[1] for x in its],
                         ['admission', 'score-admission', 'use-one', 'use-two', 'score-uses'])
        for x in its:
            self.assertTrue(x['condition'] and x['check'])
            self.assertRegex(x['command'], r'gq run -c cpu:(\d) .*-n "embed-write MV-133 .*OPENBLAS_NUM_THREADS=\1 '
                                           r'OMP_NUM_THREADS=\1 MKL_NUM_THREADS=\1 ')
            self.assertNotIn('KEY', x['command'])


# --- the whole of Step 2 -------------------------------------------------------------------------------------------

class Step2(World):
    def test_sonnet_beside_a_panel_of_three_to_the_end(self):
        self.freeze()
        net = Net()
        got = self.admit(net)
        self.assertEqual((got['judges'], len(net.sent)), (dict(sonnet='admitted', haiku='admitted'), 2 * ADMISSION))
        net = Net()
        self.command('use-one', '--allow-cloud', net=net)  # MV-127 has not even begun
        self.assertEqual((len(net.prompts('sonnet')), net.prompts('haiku')), (9 * self.ONE, []))
        self.local_round()
        net = Net()
        self.command('use-two', '--allow-cloud', net=net)
        self.assertEqual((len(net.prompts('sonnet')), net.prompts('haiku')), (6 * self.PAIRS, []))
        self.panel()
        before = self.stored(self.paths.out)
        self.command('score-uses')
        self.assertEqual(self.stored(self.paths.out), before)  # MV-132's files are read, never changed
        old, res = json.loads(before['results.json']), self.results()
        self.assertEqual(res['end'], 'Sonnet is reported beside the others')
        self.assertEqual((res['mv132']['end'], res['mv132']['judges']), (old['end'], old['judges']))
        self.assertEqual(old['end'], 'a panel of three')
        one = res['use_one']
        self.assertEqual((one['sentences'], one['wordings'], one['mv127_chose']), (self.ONE, ['P', 'M', 'C'], 'M'))
        self.assertEqual(set(one['pairs']), {'gemma+qwen', *(f'sonnet+{x}' for x in (*oj.JUDGES, *d132.READERS))})
        self.assertEqual(one['pairs']['sonnet+kimi']['alone']['C']['kappa']['C']['point'], 1.0)
        its = json.dumps(old['use_one']['pairs']['kimi+gemma'], sort_keys=True).replace('"kimi"', '"sonnet"')
        self.assertEqual(one['pairs']['sonnet+gemma'], json.loads(its))  # the same fake answers
        self.assertEqual(set(one['splits']), {'sonnet'})
        two = res['use_two']
        self.assertEqual(two['sonnet'], old['use_two']['judges']['kimi'])
        self.assertEqual((two['mv132_judges'], two['same_pairs_as_mv132']), (old['use_two']['judges'], True))
        self.assertEqual(set(res['admission']), {'sonnet', 'haiku'})
        self.assertEqual(res['admission']['haiku']['figures']['trial_parsed'], 16)
        for said in ('Claude Opus', 'not independent'):
            self.assertIn(said, res['independence'])
            self.assertIn(said, got['independence'])
        self.assertGreater(res['tokens']['sonnet']['cache_read_input_tokens'], 0)

    def test_the_same_figures_if_mv132_has_one_judge_or_none(self):
        self.ready()
        for name in ('use-one', 'use-two'):
            self.command(name, '--allow-cloud')
        mute = base.Net(lambda judge, prompt, k: 'I cannot say.')
        self.panel(mute)
        self.command('score-uses')
        res = self.results()
        self.assertEqual((res['mv132']['end'], res['mv132']['judges']), ('no usable panel', []))
        self.assertEqual(set(res['use_one']['pairs']), {'sonnet+gemma', 'sonnet+qwen', 'gemma+qwen'})
        self.assertTrue(res['use_one']['measured'] and res['use_two']['measured'])

    def test_mv132_is_waited_for_unless_it_is_left_out_by_name(self):
        self.ready()
        for name in ('use-one', 'use-two'):
            self.command(name, '--allow-cloud')
        with self.assertRaisesRegex(SystemExit, 'MV-132'):
            self.command('score-uses')
        self.command('score-uses', '--without-mv132')
        self.assertEqual(self.results()['mv132'], dict(end='not scored; left out', judges=[], results_sha256=None))

    def test_a_judge_of_mv132_that_read_less_cuts_only_its_own_pair(self):
        self.ready()
        for name in ('use-one', 'use-two'):
            self.command(name, '--allow-cloud')
        self.panel()
        journal = oj._journal(self.paths, 'one', 'kimi')
        journal.write_text(''.join(journal.read_text().splitlines(True)[:9 * 10]))
        self.command('score-uses')
        pairs = self.results()['use_one']['pairs']
        self.assertEqual([pairs[f'sonnet+{j}']['alone']['P']['sentences'] for j in ('deepseek', 'kimi', 'gemma')],
                         [self.ONE, 10, self.ONE])

    # --- sealed ------------------------------------------------------------------------------------------------------

    def test_the_screen_and_the_files_say_nothing_about_the_answers(self):
        self.freeze()
        self.local_round(frozen=None, status='round_2', best='C')
        shown = []
        for answer in (None, lambda judge, prompt, k: right(prompt) if target(prompt) in base.RIGHT else f'1: {ROLES[0]}'):
            for p in (self.mine.ledger, self.mine.out / 'admission.json', *self.mine.out.glob('use-two.json'),
                      *(self.mine.out / 'run').glob('*')):
                p.unlink(missing_ok=True)
            got = self.admit(Net(answer))
            uses = [self.command(name, '--allow-cloud', net=Net(answer)) for name in ('use-one', 'use-two')]
            files = {k: v for k, v in self.stored().items() if not k.startswith('run/')}
            shown.append((got, uses, files))
            for use in uses:
                self.assertEqual(set(use), {'phase', 'stopped', 'errors', 'money', 'tokens'})
        self.assertEqual(shown[0], shown[1])
        self.assertEqual(set(shown[0][2]), {'plan.json', 'admission.json', 'use-two.json', 'cloud.lock'})
        blob = json.dumps(shown[0][:2]) + shown[0][2]['admission.json'].decode()
        for word in (*oj.figures({}, oj.admission_jobs(json.loads(shown[0][2]['plan.json']))), 'kappa', 'share', *ROLES):
            self.assertNotIn(word, blob)

    def test_scoring_refuses_before_it_opens_a_journal_until_the_wording_is_final(self):
        self.ready(frozen=None, status='round_2', best='C')
        for name in ('use-one', 'use-two'):
            self.command(name, '--allow-cloud')
        before = self.stored()
        for more in ((), ('--close',), ('--without-mv132',), ('--ruling', 'round-2-not-measured')):
            with mock.patch.object(oj, '_done', side_effect=AssertionError('a journal was opened')), \
                    self.assertRaisesRegex(SystemExit, 'has not ended'):
                self.command('score-uses', *more)
        self.assertEqual(self.stored(), before)
        self.decide('results-round-2.json', status='frozen', frozen='C2')  # Sonnet reads P, M and C only (D-147)
        self.command('score-uses', '--without-mv132')
        res = self.results()
        self.assertEqual((res['use_one']['wordings'], res['use_one']['mv127_chose'], res['use_two']['wording']), (['P', 'M', 'C'], 'C2', 'C'))

    def test_use_two_waits_for_the_final_score_of_round_1_and_takes_mv132s_pairs(self):
        self.freeze()
        self.admit()
        net = Net()
        with self.assertRaisesRegex(SystemExit, 'round 1 of MV-127 has not ended'):
            self.command('use-two', '--allow-cloud', net=net)
        self.local_round(frozen='C')
        self.old('admission', '--allow-cloud')
        self.old('score-admission')
        self.old('use-two', '--allow-cloud', '--ruling', 'round-1-not-measured')
        with self.assertRaisesRegex(SystemExit, 'round-1-not-measured'):
            self.command('use-two', '--allow-cloud', net=net)
        self.assertEqual((net.sent, (self.mine.out / 'use-two.json').exists()), ([], False))
        self.command('use-two', '--allow-cloud', '--ruling', 'round-1-not-measured', net=net)
        self.assertEqual((self.mine.out / 'use-two.json').read_bytes(), (self.paths.out / 'use-two.json').read_bytes())

    # --- trouble -----------------------------------------------------------------------------------------------------

    def test_kill_and_resume_ask_only_what_is_open(self):
        self.freeze()
        for name, whole in (('admission', 2 * ADMISSION), ('use-one', 9 * self.ONE), ('use-two', 6 * self.PAIRS)):
            if name == 'use-one':
                self.command('score-admission')
                self.local_round()
            first, second, third = Net(), Net(), Net()
            first.fail = lambda *a: Kill() if len(first.sent) > whole // 3 else None
            with self.assertRaises(Kill):
                self.command(name, '--allow-cloud', net=first)
            for p in (*(self.mine.out / 'run').glob('*.jsonl'), self.mine.ledger):
                with p.open('a') as f:
                    f.write('{"event": "job", "job_k')
            with self.assertWarns(UserWarning):
                self.command(name, '--allow-cloud', net=second)
            answered = len(first.sent) - (2 if name == 'admission' else 1)
            self.assertIn(answered + len(second.sent), (whole, whole + 1))
            self.command(name, '--allow-cloud', net=third)
            self.assertEqual(third.sent, [])
        self.command('score-uses', '--without-mv132')
        self.assertEqual(self.results()['use_one']['sentences'], self.ONE)

    def test_an_outage_in_the_trial_is_a_stop_and_costs_no_answer(self):
        self.freeze()
        got = self.command('admission', '--allow-cloud', net=Net(fail=lambda *a: http_error(529)))
        self.assertEqual(set(got['stopped']), {'sonnet', 'haiku'})
        with self.assertRaisesRegex(SystemExit, 'not finished'):
            self.command('score-admission')
        self.assertEqual(self.admit()['judges'], dict(sonnet='admitted', haiku='admitted'))

    # --- a trial that fails for a technical reason (D-149) -----------------------------------------------------------

    def test_a_trial_that_fails_for_technical_reasons_ends_in_a_state_of_its_own(self):
        for cuts, mute, technical in ((2, 0, True), (16, 0, True), (1, 1, True), (2, 2, False), (0, 2, False), (1, 0, None)):
            with self.subTest(cuts=cuts, mute=mute):
                self.freeze()
                seen = []

                def place(prompt):
                    seen.extend([prompt] if prompt not in seen else [])
                    return seen.index(prompt)
                net = Net(lambda j, p, k: 'I cannot say.' if j == 'sonnet' and cuts <= place(p) < cuts + mute else right(p),
                          fail=lambda j, p, k: CUT if j == 'sonnet' and place(p) < cuts and k == 1 else None)
                shown = self.command('admission', '--allow-cloud', net=net)
                got = self.command('score-admission')
                closed = (self.mine.out / 'admission.json').exists()
                if technical:
                    self.assertEqual((got['end'], got['technical'], closed), (
                        'trial failed, technical', dict(sonnet=dict(cut=cuts)), False))
                    self.assertEqual((shown['end'], shown['technical']), (got['end'], got['technical']))
                    again = Net()
                    self.command('admission', '--allow-cloud', net=again)
                    self.assertEqual(again.sent, [])  # nothing is asked anew: what is done next is the planner's to say
                    with self.assertRaisesRegex(SystemExit, 'not closed'):
                        self.command('use-one', '--allow-cloud')
                    got = self.command('score-admission', '--close', 'sonnet')
                    self.assertEqual((got['judges'], got['stops']), (
                        dict(sonnet='lost', haiku='admitted'), dict(sonnet='trial failed, technical')))
                else:
                    self.assertEqual((closed, 'end' in shown), (True, False))
                    self.assertEqual(got['judges']['sonnet'], 'admitted' if technical is None else 'failed')
                for p in sorted(self.mine.out.rglob('*'), reverse=True):
                    p.rmdir() if p.is_dir() else p.unlink()
                self.mine.ledger.unlink()

    def test_both_models_can_be_given_up(self):
        self.freeze()
        net = Net(fail=lambda j, *a: CUT if j == 'sonnet' else http_error(404))
        self.command('admission', '--allow-cloud', net=net)
        self.assertEqual(self.command('score-admission')['technical'], dict(sonnet=dict(cut=16)))
        with self.assertRaisesRegex(SystemExit, 'haiku is not finished'):
            self.command('score-admission', '--close', 'sonnet')
        got = self.command('score-admission', '--close', 'sonnet', '--close', 'haiku')
        self.assertEqual(got['judges'], dict(sonnet='lost', haiku='lost'))

    # --- MV-132 in two folders (D-149) -------------------------------------------------------------------------------

    def test_the_judges_of_both_modules_of_mv132_are_read(self):
        self.ready()
        for name in ('use-one', 'use-two'):
            self.command(name, '--allow-cloud')
        self.panel()
        self.command('score-uses')
        whole = self.results()
        first, second = self.paths.out, self.paths.out / 'second'
        (second / 'run').mkdir(parents=True)
        (second / 'plan.json').write_bytes((first / 'plan.json').read_bytes())  # the second module is frozen
        for p in (self.mine.out / 'results.json', *(first / 'run').glob('one-*')):
            if 'minimax' not in p.name:
                p.unlink() if p.parent == self.mine.out else p.rename(second / 'run' / p.name)
        with self.assertRaisesRegex(SystemExit, 'MV-132 has no result yet'):  # a result of the first module alone is not the row's
            self.command('score-uses')
        for name in ('results.json', 'use-two.json'):
            (first / name).rename(second / name)
        before = self.stored(first)
        self.command('score-uses')
        self.assertEqual((self.results(), self.stored(first)), (whole, before))
        self.assertEqual(whole['mv132']['judges'], ['deepseek', 'minimax', 'kimi'])

    def test_use_two_takes_the_pairs_of_either_module(self):
        self.ready()
        self.old('admission', '--allow-cloud')
        self.old('score-admission')
        self.old('use-two', '--allow-cloud', '--ruling', 'round-1-not-measured')
        (self.paths.out / 'second').mkdir()
        (self.paths.out / 'use-two.json').rename(self.paths.out / 'second' / 'use-two.json')
        with self.assertRaisesRegex(SystemExit, 'round-1-not-measured'):
            self.command('use-two', '--allow-cloud')
        self.command('use-two', '--allow-cloud', '--ruling', 'round-1-not-measured')

    def test_limits_cut_replies_and_refusals_on_the_way(self):
        self.ready()
        refused = oj.judge_prompt('M', *self.place(0), d132.build_arms())
        seen = {}

        def fail(judge, prompt, k):
            if prompt == refused:
                return REFUSAL
            n = seen[prompt] = seen.get(prompt, 0) + 1
            return {1: http_error(429), 2: http_error(529), 3: CUT}.get(n)
        net = Net(fail=fail)
        got = self.command('use-one', '--allow-cloud', net=net)
        self.assertEqual((got['stopped'], got['errors']), ({}, dict(sonnet=dict(refusal=3))))  # asked once for each read
        self.assertEqual(len(net.sent), 9 * self.ONE + 3 * (3 * self.ONE - 1))
        self.command('use-two', '--allow-cloud')
        self.command('score-uses', '--without-mv132')
        res = self.results()
        self.assertEqual(res['use_one']['pairs']['sonnet+gemma']['alone']['M']['answered']['sonnet'], self.ONE - 1)
        self.assertEqual(res['replies']['one']['refusals'], dict(bio=3))

    def place(self, n):
        doc, section, i = json.loads((self.mine.out / 'plan.json').read_text())['order'][n]
        return oj.Public(self.paths.public).sections[doc, section], i

    def test_the_hundred_dollar_stop_with_the_spending_of_another_row_in_the_ledger(self):
        self.ready()
        spent = exp.KeyLedger(self.mine.ledger, 'x', {}).spent
        self.spend_elsewhere(100 - spent - 0.5)
        net = Net()
        got = self.command('use-one', '--allow-cloud', net=net)
        self.assertEqual(got['stopped'], dict(sonnet='the 100 USD of the key'))
        self.assertTrue(0 < len(net.sent) < 9 * self.ONE)
        self.assertLessEqual(got['money']['key_spent_usd'], 100)
        self.assertLessEqual(got['money']['spent_usd'], spent + 0.5)
        again = Net()
        self.assertEqual(self.command('use-one', '--allow-cloud', net=again)['stopped'], got['stopped'])
        self.assertLess(len(again.sent), 3)
        with self.assertRaisesRegex(SystemExit, 'not finished'):
            self.command('score-uses', '--without-mv132')
        self.command('score-uses', '--without-mv132', '--close')
        res = self.results()
        self.assertEqual(res['end'], 'Sonnet is reported on the part it has read')
        self.assertTrue(0 < res['use_one']['sentences'] < self.ONE)
        self.assertEqual((res['use_two']['measured'], res['use_two']['why']), (False, 'use two was never begun'))

    def test_the_runaway_stop_of_one_phase(self):
        self.ready()
        held = json.loads(self.mine.record.read_text())
        held['budget']['one']['sonnet']['cap_usd'] = 0.3
        self.mine.record.write_text(json.dumps(held))
        with mock.patch.object(exp, 'verify_freeze'):
            self.assertEqual(self.command('use-one', '--allow-cloud')['stopped'], dict(sonnet='runaway stop'))
            self.assertEqual(self.command('use-two', '--allow-cloud')['stopped'], {})

    def test_one_model_that_will_not_answer_is_given_up_by_name(self):
        self.freeze()
        self.command('admission', '--allow-cloud', net=Net(fail=lambda j, *a: http_error(404) if j == 'haiku' else None))
        for more in ((), ('--close', 'sonnet')):
            with self.assertRaisesRegex(SystemExit, 'haiku is not finished'):
                self.command('score-admission', *more)
        got = self.command('score-admission', '--close', 'haiku')
        self.assertEqual((got['judges'], got['stops']), (dict(sonnet='admitted', haiku='lost'), dict(haiku='provider: http 404')))
        self.command('use-one', '--allow-cloud')

    def test_sonnet_fails_or_is_lost_and_the_row_still_ends(self):
        for net, close, said, end in (
                (Net(lambda j, p, k: f'1: {ROLES[0]}' if j == 'sonnet' else right(p)), (), 'failed', 'Sonnet failed the admission'),
                (Net(fail=lambda j, *a: http_error(404) if j == 'sonnet' else None), ('--close', 'sonnet'), 'lost',
                 'Sonnet was lost in the admission')):
            self.freeze()
            got = self.admit(net, close)
            self.assertEqual(got['judges'], dict(sonnet=said, haiku='admitted'))
            if said == 'failed':
                self.assertEqual(got['failed'], dict(sonnet=['rule check', 'repeat check']))
                self.assertEqual(len(net.prompts('sonnet')), 16 + 84 * 3)  # nothing is asked after a failed check
            for name in ('use-one', 'use-two'):
                with self.assertRaisesRegex(SystemExit, 'Sonnet was not admitted'):
                    self.command(name, '--allow-cloud')
            with self.assertRaisesRegex(SystemExit, 'has not ended'):
                self.command('score-uses')
            self.local_round()
            self.command('score-uses')
            res = self.results()
            self.assertEqual((res['end'], res['use_one']['measured'], res['use_two']['measured']), (end, False, False))
            self.assertIn('rule_share', res['admission']['haiku']['figures'])
            for p in sorted((*self.mine.out.rglob('*'), *(self.mv127 / 'run').glob('*')), reverse=True):
                p.rmdir() if p.is_dir() else p.unlink()
            (self.mv127 / 'results-round-1.json').unlink()
            self.mine.ledger.unlink()

    def test_haiku_failing_changes_nothing_for_sonnet(self):
        self.freeze()
        wobbly = Net(lambda j, p, k: right(p) if j == 'sonnet' or target(p) in base.RIGHT else f'1: {ROLES[k % 8]}')
        got = self.admit(wobbly)
        self.assertEqual((got['judges'], got['failed']), (dict(sonnet='admitted', haiku='failed'), dict(haiku=['repeat check'])))
        self.command('use-one', '--allow-cloud')

    def test_the_uses_wait_for_the_admission_and_end_with_the_result(self):
        self.freeze()
        for name in ('use-one', 'use-two', 'score-uses'):
            with self.assertRaises(SystemExit):
                self.command(name, *(() if name == 'score-uses' else ('--allow-cloud',)))
        self.admit()
        with self.assertRaisesRegex(SystemExit, 'closed'):
            self.command('admission', '--allow-cloud')
        self.local_round()
        with oj._alone(self.mine), self.assertRaisesRegex(SystemExit, 'lock'):
            self.command('use-one', '--allow-cloud')
        self.command('use-one', '--allow-cloud')
        self.command('use-two', '--allow-cloud')
        self.command('score-uses', '--without-mv132')
        with self.assertRaisesRegex(SystemExit, 'scored'):
            self.command('use-one', '--allow-cloud')


if __name__ == '__main__':
    unittest.main()
