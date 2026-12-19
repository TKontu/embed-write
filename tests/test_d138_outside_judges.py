"""Offline tests for experiments.d138_outside_judges (MV-132 Step 1). Invented text only; no request leaves a test."""
from __future__ import annotations

import ast
from collections import Counter
import contextlib
import copy
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d138_outside_judges as exp

ROLES = d132.ROLES
PRIVATE = 'Zebra ledger copper anvil thirteen willow quartz.'
PRIVATE_2 = 'Marble otter lantern sixty velvet harbour plum.'  # a sentence of round 2
KEY = 'test-key-0123456789'


def _section(doc, source, n=20, sec='s1'):
    frames = [[f'In {doc} the pump number {k * 5 + i} ran for {i + 2} hours.' for i in range(5)] for k in range(n // 5)]
    return {'doc': doc, 'section': sec, 'domain': source, 'source': source, 'heading': f'Part of {doc}',
            'paragraphs': [{'paragraph': k, 'text': ' '.join(f), 'frame': f} for k, f in enumerate(frames)]}


def _folder(root, name, docs):
    folder = root / name
    (folder / 'raw').mkdir(parents=True)
    sections, manifest = [], []
    for k in range(docs):
        source = 'arxiv' if k % 3 else 'gutenberg'
        doc, raw = f'{name}_{source}_{k:02d}', f'raw {name} {k}'.encode()
        (folder / 'raw' / f'{doc}.txt').write_bytes(raw)
        sections.append(_section(doc, source))
        manifest.append(dict(doc_id=doc, source=source, source_id=str(k), url=f'https://example.org/{doc}',
                             license='CC BY 4.0' if k % 3 else 'Public Domain (Project Gutenberg)',
                             raw_path=f'raw/{doc}.txt', raw_sha256=hashlib.sha256(raw).hexdigest()))
    data = d132.row_bytes(sections)
    (folder / 'sections.jsonl').write_bytes(data)
    (folder / 'manifest.json').write_text(json.dumps(
        dict(documents=manifest, sections_sha256=hashlib.sha256(data).hexdigest())))
    (folder / 'eval_plan.json').write_text(json.dumps(dict(stretches=[
        dict(doc=s['doc'], section=s['section'], start=0, end=20) for s in sections])))
    return sections


def _row(section, source=None):
    return d132._row(section, (0, 20), source or section['source'])


def _private_row(first=PRIVATE):
    frame = [first] + [f'Hidden line {i} of the secret report stays at home.' for i in range(19)]
    return {'doc': 'secret-doc', 'section': 's', 'area': 'x', 'use': 'main', 'heading': 'Secret', 'stretch': [0, 20],
            'paragraphs': [{'text': ' '.join(frame), 'frame': frame}], 'source': 'private'}


class Reply(io.BytesIO):
    status = 200


class Net:
    """Stands where the network is. Records every byte that would leave and answers for both judges."""

    def __init__(self, answer=None, *, fail=None, tokens=0.25, cached=0):
        self.answer = answer or (lambda judge, prompt, k: right(prompt))
        self.fail, self.tokens, self.cached = fail or (lambda judge, prompt, k: None), tokens, cached
        self.sent, self.count, self.lock = [], {}, threading.Lock()

    def open(self, opener, request, data=None, timeout=None):
        body = json.loads(request.data)
        judge = next(j for j, x in exp.JUDGES.items() if x['url'] == request.full_url)
        prompt = body['messages'][0]['content']
        with self.lock:
            self.sent.append((judge, body, dict(request.header_items())))
            k = self.count[judge, prompt] = self.count.get((judge, prompt), 0) + 1
        bad = self.fail(judge, prompt, k)
        if isinstance(bad, Exception):
            raise bad
        text = self.answer(judge, prompt, k)
        data = dict(model=body['model'], system_fingerprint='fp1', choices=[dict(
            finish_reason='stop', message=dict(content=text))], usage=dict(
            prompt_tokens=int(len(prompt.encode()) * self.tokens), completion_tokens=9, cached_tokens=self.cached))
        if isinstance(bad, dict):
            data = {**data, **bad}
        return Reply(json.dumps(data).encode())

    def prompts(self, judge=None):
        return [b['messages'][0]['content'] for j, b, _ in self.sent if judge in (None, j)]


def target(prompt):
    return prompt.rsplit('1. SENTENCE: ', 1)[1].strip()


RIGHT = {x['text']: x['role'] for x in d132.RULE_CHECK}


def right(prompt):
    """The right answer on the rule check; elsewhere a steady role made from the sentence."""
    t = target(prompt)
    return '1: ' + RIGHT.get(t, ROLES[int(hashlib.sha256(t.encode()).hexdigest(), 16) % 8])


def http_error(code):
    return urllib.error.HTTPError('https://x', code, 'no', {}, None)


class World(unittest.TestCase):
    """The whole of Step 2 on invented text, through the module's own commands, with sockets blocked."""
    ONE, PAIRS, REPEAT = 24, 6, 12

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.sections = _folder(root, 'public', 12)
        _folder(root, 'ood', 12)
        self.mv127 = root / 'mv127'
        self.rows = [_row(s) for s in self.sections] + [_private_row()]
        (root / 'env').write_text(''.join(f'{x["key"]}={KEY}\n' for x in exp.JUDGES.values()))
        (root / 'ood05.jsonl').write_text('{"event": "reserve", "id": 1, "usd": 9.0}\n'
                                          '{"event": "settle", "id": 1, "usd": 2.85361}\n')
        self.paths = exp.Paths(out=root / 'out', mv127=self.mv127, public=root / 'public', ood01=root / 'ood',
                               record=root / 'record.json', d132_record=root / 'd132.json',
                               d132_amendment=root / 'amendment-record.json', ood05_ledger=root / 'ood05.jsonl',
                               env_file=root / 'env')
        self.write_rows()
        expected = {'arxiv': [8, 160, 8], 'gutenberg': [4, 80, 4], 'private': [1, 20, 1]}
        blocked = mock.Mock(side_effect=AssertionError('a socket was opened'))
        for patch in (mock.patch.object(exp, 'PATHS', self.paths), mock.patch.object(exp, 'EXPECTED', expected),
                      mock.patch.object(exp, 'ONE', self.ONE), mock.patch.object(exp, 'PAIRS', self.PAIRS), mock.patch.object(exp, 'REPEAT', self.REPEAT),
                      mock.patch.object(exp, 'DRAWS', 20), mock.patch.object(exp, 'MIN_ONE', 8),
                      mock.patch.object(exp, 'MIN_PAIRS', 2), mock.patch.object(exp.time, 'sleep'),
                      mock.patch.object(os, 'fsync'), mock.patch.object(d132, 'verify_freeze', return_value={'ok': True}),
                      mock.patch.object(socket.socket, 'connect', blocked),
                      mock.patch.object(socket, 'create_connection', blocked),
                      mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease'})):
            patch.start()
            self.addCleanup(patch.stop)
        for name in (x['key'] for x in exp.JUDGES.values()):
            os.environ.pop(name, None)

    def write_rows(self):
        self.mv127.mkdir(exist_ok=True)
        files = {'round-1.jsonl': d132.row_bytes(self.rows),
                 'round-2.jsonl': d132.row_bytes([self.rows[0], _private_row(PRIVATE_2)])}
        for name, data in files.items():
            (self.mv127 / name).write_bytes(data)
        self.paths.d132_record.write_text(json.dumps({'sha256': {
            name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}))

    def command(self, name, *args, net=None):
        screen, net = io.StringIO(), net or Net()
        with mock.patch.object(urllib.request.OpenerDirector, 'open', lambda o, r, data=None, timeout=None: net.open(
                o, r, data, timeout)), contextlib.redirect_stdout(screen):
            exp.main([name, *args])
        return json.loads(screen.getvalue())

    def freeze(self):
        return self.command('freeze')

    def admit(self, net=None, close=()):
        self.command('admission', '--allow-cloud', net=net)
        return self.command('score-admission', *close)

    def local_round(self, frozen='M', status='frozen', name='results-round-1.json', answer=None, best=None):
        """MV-127's round 1 as its own commands leave it: two full journals and the decision."""
        jobs = d132.build_jobs('round1', self.rows)
        answer = answer or (lambda who, task, text: (len(text) + (who == 'qwen' and text.endswith('2 hours.'))) % 8 + 1)
        for who in d132.READERS:
            for job in jobs:
                texts = d132._frames(self.rows[job['row']])[slice(*job['chunk'])]
                labels = ['no' if job['task'] in d132.MARK_TASKS else answer(who, job['task'], t) for t in texts]
                d114._append_jsonl(self.mv127 / 'run' / f'round1-{who}.jsonl',
                                   dict(event='job', **job, status='ok', labels=labels))
        self.decide(name, status=status, frozen=frozen, best=best)

    def decide(self, name, **decision):
        (self.mv127 / name).write_text(json.dumps({'decision': decision}))

    def results(self):
        return json.loads((self.paths.out / 'results.json').read_text())


# --- settings ------------------------------------------------------------------------------------------------------

class Settings(unittest.TestCase):
    def test_two_judges_with_host_key_price_and_dated_source(self):
        self.assertEqual(list(exp.JUDGES), ['deepseek', 'minimax'])
        for x in exp.JUDGES.values():
            self.assertTrue(x['url'].startswith('https://' + x['host'] + '/'))
            self.assertEqual(x['body']['thinking'], {'type': 'disabled'})
            self.assertTrue(0 < x['usd']['hit'] < x['usd']['input'] < x['usd']['output'])
            self.assertTrue(x['sources'] and x['open'])
        self.assertEqual(exp.LOOKED_UP, '2026-12-19')
        self.assertEqual(exp.JUDGES['deepseek']['model'], 'deepseek-flash')
        self.assertEqual(exp.JUDGES['minimax']['model'], 'MiniMax-M3')
        self.assertNotIn('temperature', exp.JUDGES['minimax']['body'])  # documented as fixed, not settable

    def test_bars_are_those_of_the_decisions(self):
        self.assertEqual(exp.BARS, dict(trial_parsed_least=15, trial_calls=16, rule_share_least=0.85,
                                        repeat_share_least=0.88))
        self.assertEqual((exp.READS, exp.ROW_USD, exp.CEILING_USD, exp.CAP_TIMES), (3, 10.00, 48.00, 1.5))

    def test_what_the_repeat_sentences_can_tell_apart(self):
        got = exp.repeat_power()
        self.assertEqual((got['sentences'], got['needed']), (60, 53))
        self.assertLess(got['passes_if_true_share_is']['0.80'], 0.10)
        self.assertGreater(got['passes_if_true_share_is']['0.95'], 0.95)


# --- prompts and answers -------------------------------------------------------------------------------------------

class Prompts(unittest.TestCase):
    def setUp(self):
        self.arms, self.view = d132.build_arms(), _section('d', 'arxiv')

    def test_a_role_request_is_the_local_readers_prompt_with_one_target(self):
        for w in 'PMC':
            self.assertEqual(exp.judge_prompt(w, self.view, 7, self.arms),
                             d132.role_prompt(w, self.view, (7, 8), self.arms))

    def test_use_two_allows_two_functions_and_unclear_and_changes_nothing_else(self):
        for w in 'PMC':
            a, b = (exp.judge_prompt(w, self.view, 7, self.arms, two=t) for t in (False, True))
            self.assertIn('1: two functions: <move name> + <move name>', b)
            self.assertIn('1: unclear', b)
            self.assertNotIn('exactly one move', b)
            for old, new in exp.TWO_CHANGES:
                b = b.replace(new, old)
            self.assertEqual(a, b)

    def test_no_prompt_names_a_reader_a_judge_a_wording_or_that_there_are_several(self):
        for w in 'PMC':
            for two in (False, True):
                head = exp.head_of(w, self.arms, two)
                self.assertIsNone(exp.TELLS.search(head), (w, two))
        for planted in ('Another judge said method.', 'Qwen and Gemma differ.', 'This is wording C.', 'kimi', 'Arm P'):
            with self.assertRaises(exp.Refused):
                exp.Gate([f'{planted} Read.\n\n'], [], [], [])

    def test_parse_two(self):
        a, b = ROLES[4], ROLES[5]
        for text, want in ((f'1: {a}', 5), (f'1: two functions: {a} + {b}', [5, 6]), (f'1: Two functions: {b} and {a}', [5, 6]),
                           ('1: unclear', exp.UNCLEAR), ('1: other', 0), (f'1: two functions: {a}', None),
                           (f'1: two functions: {a} + {a}', None), ('method', None), ('1: no idea', None), ('', None)):
            self.assertEqual(exp.parse_two(text), want, text)

    def test_vote(self):
        u, two = exp.UNCLEAR, exp.TWO_OPEN
        for reads, want in (([1, 1, 1], (1, '3')), ([1, 2, 1], (1, '2-1')), ([1, 2, 3], (u, '1-1-1')),
                            ([1, None, 1], (1, '2')), ([1, 2, None], (None, '1-1')), ([None] * 3, (None, '')),
                            ([1, None, None], (None, '1')), ([0, 0, 4], (0, '2-1')), ([u, u, 1], (u, '2-1')),
                            ([[1, 2], [1, 2], 3], ([1, 2], '2-1')), ([[1, 2], [1, 3], 4], (two, '1-1-1'))):
            self.assertEqual(exp.vote(reads), want, reads)

    def test_unclear_never_counts_as_equal(self):
        u = exp.UNCLEAR
        self.assertEqual(exp.equal_share([1, u, 2, None, 0], [1, u, 3, None, 0]), 2 / 5)
        self.assertEqual(exp.equal_share([u] * 4, [u] * 4), 0.0)
        self.assertIsNone(exp.equal_share([], []))


# --- private text --------------------------------------------------------------------------------------------------

class PrivateText(World):
    def planted(self):
        """The five rows of the packet, each with the same private sentence somewhere."""
        private = _private_row()
        mixed = _row(self.sections[1])
        mixed['paragraphs'][1] = private['paragraphs'][0]
        unknown, missing = _row(self.sections[1], 'newspaper'), _row(self.sections[1])
        del missing['source']
        return {'private': private, 'relabelled': {**private, 'source': 'arxiv'}, 'one private paragraph': mixed,
                'unknown source': unknown, 'missing source': missing}

    def test_each_planted_row_is_refused_before_a_prompt_is_built(self):
        public = exp.Public(self.paths.public)
        self.assertEqual(public.prove(_row(self.sections[1]))['doc'], self.sections[1]['doc'])
        with mock.patch.object(exp, 'judge_prompt') as built:
            for name, row in self.planted().items():
                with self.assertRaises(exp.Refused, msg=name):
                    public.prove(row)
            built.assert_not_called()

    def test_a_relabelled_row_with_a_public_document_id_is_refused(self):
        row = {**_private_row(), 'source': 'arxiv', 'doc': self.sections[1]['doc'], 'section': 's1'}
        with self.assertRaises(exp.Refused):
            exp.Public(self.paths.public).prove(row)
        gutenberg = _row(self.sections[0], 'arxiv')  # public text under the other source's name
        with self.assertRaises(exp.Refused):
            exp.Public(self.paths.public).prove(gutenberg)

    def test_a_licence_that_is_not_allowed_is_refused(self):
        held = json.loads((self.paths.public / 'manifest.json').read_text())
        held['documents'][1]['license'] = 'CC BY-NC 4.0'
        (self.paths.public / 'manifest.json').write_text(json.dumps(held))
        with self.assertRaises((exp.Refused, ValueError)):
            exp.Public(self.paths.public)

    def test_a_planted_row_in_the_file_stops_the_commands_with_no_byte_sent(self):
        self.freeze()
        for name, row in self.planted().items():
            if name == 'private':
                continue  # the file holds private rows by design; the next test follows them
            with self.subTest(name):
                kept = self.rows
                self.rows = [*kept, row]
                self.write_rows()
                net = Net()
                with self.assertRaises((exp.Refused, SystemExit)):
                    self.command('admission', '--allow-cloud', net=net)
                with self.assertRaises((exp.Refused, SystemExit)):
                    exp.public_rows(self.rows, exp.Public(self.paths.public))
                self.assertEqual(net.sent, [])
                self.assertFalse((self.paths.out / 'ledger.jsonl').exists())
                self.rows = kept
                self.write_rows()

    def test_the_finished_prompt_is_checked_again_just_before_sending(self):
        self.freeze()
        gate, ledger = exp.build_gate(self.paths, d132.build_arms()), exp.Ledger(self.paths.out / 'ledger.jsonl', {})
        cloud, arms, net = exp.Cloud(gate, ledger, self.paths, allow_cloud=True), d132.build_arms(), Net()
        good = exp.judge_prompt('C', self.sections[1], 3, arms)
        forged = [exp.judge_prompt('C', row, 0, arms) for row in self.planted().values() if 'secret' in row['doc']]
        forged += [exp.judge_prompt('C', self.planted()['one private paragraph'], 0, arms),
                   good.replace(target(good), PRIVATE), good + PRIVATE, PRIVATE + good,
                   good.replace('Reply with one line', PRIVATE + ' Reply with one line'), PRIVATE]
        with mock.patch.object(urllib.request.OpenerDirector, 'open', lambda o, r, data=None, timeout=None: net.open(o, r)):
            for prompt in forged:
                with self.assertRaises(exp.Refused):
                    cloud.ask('minimax', 'admission', prompt)
            self.assertEqual(net.sent, [])
            self.assertEqual(ledger.requests, 0)  # nothing is even reserved
            self.assertIsNotNone(cloud.ask('minimax', 'admission', good)['text'])
        self.assertEqual(len(net.sent), 1)

    def test_an_instruction_that_holds_private_words_is_refused(self):
        with self.assertRaises(exp.Refused):
            exp.Gate([f'Read. {PRIVATE}\n\n'], [], [], [_private_row()])

    def test_an_amended_wording_with_a_private_sentence_of_either_round_sends_nothing(self):
        # D-145, M1: the auditor's case. Nothing is sent, no money is reserved, and the choice is not fixed by it.
        self.freeze()
        self.admit()
        self.local_round(frozen=None, status='round_2', best='C')
        self.decide('results-round-2.json', status='frozen', frozen='C2')
        ledger, before = self.paths.out / 'ledger.jsonl', (self.paths.out / 'ledger.jsonl').read_bytes()
        for private in (PRIVATE, PRIVATE_2):
            with self.subTest(private):
                arms, net = d132.build_arms(), Net()
                arms['C2'] = copy.deepcopy(arms['C'])
                arms['C2']['roles'][0]['definition'] += ' ' + private
                with mock.patch.object(d132, '_arms_for', return_value=(arms, 'C')), self.assertRaises(exp.Refused):
                    self.command('uses', '--allow-cloud', net=net)
                self.assertEqual(net.sent, [])
                self.assertEqual(ledger.read_bytes(), before)
                self.assertFalse((self.paths.out / 'choice.json').exists())

    def test_a_missing_or_altered_file_of_either_round_stops_before_anything_is_sent(self):
        self.freeze()
        for name in ('round-1.jsonl', 'round-2.jsonl'):
            path = self.mv127 / name
            held = path.read_bytes()
            for what, data in (('missing', None), ('altered', held + d132.row_bytes([_private_row('Other words.')]))):
                with self.subTest(f'{name} {what}'):
                    path.unlink() if data is None else path.write_bytes(data)
                    net = Net()
                    with self.assertRaises(SystemExit):
                        exp.build_gate(self.paths, d132.build_arms())
                    with mock.patch.object(exp, 'verify_freeze'), self.assertRaises(SystemExit):
                        self.command('admission', '--allow-cloud', net=net)
                    self.assertEqual(net.sent, [])
                    self.assertFalse((self.paths.out / 'ledger.jsonl').exists())
                    path.write_bytes(held)

    def test_nothing_private_leaves_in_the_whole_of_step_2(self):
        self.freeze()
        net = Net()
        self.admit(net)
        self.local_round()
        self.command('uses', '--allow-cloud', net=net)
        blob = json.dumps([b for _, b, _ in net.sent])
        self.assertGreater(len(net.sent), 1000)
        for word in ('Zebra', 'Hidden line', 'secret-doc', 'Secret'):
            self.assertNotIn(word, blob)
        public = {s for r in exp.Public(self.paths.public).sections.values() for s in d132._frames(r)}
        public |= {s for r in exp.Public(self.paths.ood01).sections.values() for s in d132._frames(r)} | set(RIGHT)
        self.assertLessEqual({target(p) for p in net.prompts()}, public)

    def test_the_local_reading_takes_private_rows_and_cannot_reach_a_cloud(self):
        self.freeze()
        self.local_round()
        client, net = LocalFake(), Net()
        with mock.patch.object(d114, 'LocalClient', return_value=client):
            self.command('local', '--reader', 'gemma', '--model', 'c0.gemma-26b', net=net)
        self.assertEqual(net.sent, [])
        self.assertTrue(client.calls)
        self.assertFalse((self.paths.out / 'ledger.jsonl').exists())

        class Reaches(LocalFake):
            def chat(self, *a, **k):  # whatever runs inside the local reading, a cloud client refuses there
                exp.Cloud(None, None, exp.PATHS, allow_cloud=True)
        with mock.patch.object(d114, 'LocalClient', return_value=Reaches()):
            with self.assertRaises(exp.Refused):
                self.command('local', '--reader', 'qwen', '--model', 'c0.qwen3.8-27b-hq', net=net)
        self.assertEqual(net.sent, [])

    def test_the_local_code_names_no_cloud_function(self):
        for f in (exp.local_jobs, exp.local_read, exp.score_local, exp.windows):
            names = {n.id for n in ast.walk(ast.parse(inspect.getsource(f))) if isinstance(n, ast.Name)}
            self.assertFalse(names & {'Cloud', 'Ledger', 'Gate', 'build_gate', 'JUDGES', 'ask_three'}, f.__name__)


# --- the client and the money --------------------------------------------------------------------------------------

class Client(World):
    def cloud(self, caps=None):
        gate = exp.build_gate(self.paths, d132.build_arms())
        self.ledger = exp.Ledger(self.paths.out / 'ledger.jsonl', caps or {})
        return exp.Cloud(gate, self.ledger, self.paths, allow_cloud=True)

    def ask(self, net, judge='deepseek', cloud=None, phase='admission'):
        prompt = exp.judge_prompt('C', self.sections[1], 3, d132.build_arms())
        with mock.patch.object(urllib.request.OpenerDirector, 'open', lambda o, r, data=None, timeout=None: net.open(o, r)):
            return (cloud or self.cloud()).ask(judge, phase, prompt)

    def test_the_request_holds_the_frozen_settings_one_message_and_nothing_more(self):
        for judge, x in exp.JUDGES.items():
            net = Net()
            got = self.ask(net, judge)
            _, body, headers = net.sent[0]
            self.assertEqual(body, {'model': x['model'], x['budget']: exp.MAX_TOKENS, **x['body'],
                                    'messages': [{'role': 'user', 'content': body['messages'][0]['content']}]})
            self.assertEqual(headers['Authorization'], f'Bearer {KEY}')
            self.assertEqual((got['fingerprint'], got['finish_reason']), ('fp1', 'stop'))

    def test_no_cloud_without_the_flag(self):
        with self.assertRaises(SystemExit):
            exp.Cloud(None, None, self.paths, allow_cloud=False)
        self.freeze()
        for name in ('admission', 'uses'):
            with self.assertRaises(SystemExit):
                self.command(name)

    def test_redirects_are_refused(self):
        handler = [h for h in self.cloud().opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler)]
        self.assertEqual(len(handler), 1)
        with self.assertRaises(ValueError):
            handler[0].redirect_request(None, None, 302, '', {}, 'https://elsewhere.example')

    def test_a_key_is_never_stored_or_shown(self):
        self.freeze()
        net = Net(lambda judge, prompt, k: f'1: {KEY}')
        self.admit(net)
        for p in self.paths.out.rglob('*'):
            if p.is_file():
                self.assertNotIn(KEY, p.read_text())
        self.paths.env_file.write_text('')
        with self.assertRaises(SystemExit) as caught:
            exp.load_keys(self.paths)
        self.assertIn('DEEPSEEK_API_KEY', str(caught.exception))
        self.assertNotIn(KEY, str(caught.exception))

    def test_a_request_is_reserved_at_its_worst_case_before_it_is_sent_and_settled_at_the_reported_tokens(self):
        seen = []
        net = Net(cached=1000)
        net.fail = lambda *a: seen.append([json.loads(x) for x in (self.paths.out / 'ledger.jsonl').read_text().splitlines()])
        got = self.ask(net, 'minimax')
        self.assertEqual([r['event'] for r in seen[0]], ['reserve'])
        size, usd = got['prompt_bytes'], exp.JUDGES['minimax']['usd']
        self.assertAlmostEqual(seen[0][0]['usd'], exp.worst_usd('minimax', size))
        tokens = int(size * 0.25)
        want = ((tokens - 1000) * usd['input'] + 1000 * usd['hit'] + 9 * usd['output']) / 1e6
        self.assertAlmostEqual(self.ledger.spent, want)
        last = json.loads((self.paths.out / 'ledger.jsonl').read_text().splitlines()[-1])
        self.assertEqual((last['judge'], last['phase'], last['prompt_tokens'], last['cached_tokens'],
                          last['completion_tokens']), ('minimax', 'admission', tokens, 1000, 9))

    def test_what_stays_reserved_and_what_is_given_back(self):
        for bad, kept in ((TimeoutError(), True), (http_error(500), True), (http_error(429), False),
                          (http_error(400), False), (socket.gaierror(), False), ({'usage': None}, True)):
            with self.subTest(repr(bad)):
                (self.paths.out / 'ledger.jsonl').unlink(missing_ok=True)
                with contextlib.suppress(exp.Stopped):
                    self.ask(Net(fail=lambda *a: bad), 'minimax')
                self.assertEqual(self.ledger.spent > 0.001, kept)

    def test_a_cut_an_empty_and_a_thinking_reply_are_no_answer(self):
        said = '1: ' + ROLES[0]
        for choice in (dict(finish_reason='length', message=dict(content=said)),
                       dict(finish_reason='stop', message=dict(content=None)),
                       dict(finish_reason='stop', message=dict(content=said, reasoning_content='Hm.')),
                       dict(finish_reason='stop', message=dict(content='<think>a</think>' + said))):
            self.assertIsNone(self.ask(Net(fail=lambda *a: {'choices': [choice]}))['text'])
        reasoned = dict(prompt_tokens=10, completion_tokens=9, completion_tokens_details=dict(reasoning_tokens=5))
        self.assertIsNone(self.ask(Net(fail=lambda *a: {'usage': reasoned}))['text'])
        self.assertIsNone(self.ask(Net(fail=lambda *a: {'choices': None}))['text'])

    def test_caps_row_and_project_total(self):
        for caps in ({('admission', 'deepseek'): 0.001}, {'admission': 0.001}):
            net = Net()
            with self.assertRaises(exp.OutOfMoney):
                self.ask(net, cloud=self.cloud(caps))
            self.assertEqual(net.sent, [])
        for name, value in (('ROW_USD', 0.001), ('CEILING_USD', exp.PRIOR_USD + 0.001)):
            with mock.patch.object(exp, name, value), self.assertRaises(exp.OutOfMoney):
                self.ask(net)
        self.assertEqual(net.sent, [])

    def test_the_ledger_survives_a_kill_and_never_forgets_a_reservation(self):
        path = self.paths.out / 'ledger.jsonl'
        a = exp.Ledger(path, {})
        rid = a.reserve(1.0, 'admission', 'deepseek')
        a.settle(rid, 0.25)
        a.reserve(2.0, 'one', 'minimax')
        with path.open('a') as f:
            f.write('{"event": "settle", "id": 2, "us')  # the kill
        b = exp.Ledger(path, {})
        self.assertEqual((b.spent, b.spent_in('one'), b.spent_in('admission', 'deepseek')), (2.25, 2.0, 0.25))
        b.settle(2, 0.5)
        self.assertEqual(exp.Ledger(path, {}).spent, 0.75)

    def test_one_ledger_for_all_judges(self):
        a = exp.Ledger(self.paths.out / 'ledger.jsonl', {})
        for judge in exp.JUDGES:
            a.reserve(4.5, 'one', judge)
        with self.assertRaises(exp.OutOfMoney):
            a.reserve(1.01, 'two', 'minimax')


# --- the end -------------------------------------------------------------------------------------------------------

GOOD = dict(trial_parsed=16, trial_calls=16, rule_share=0.9, repeat_share=0.9)


class Outcome(unittest.TestCase):
    def end(self, *facts, lost=()):
        return exp.outcome(dict(zip(exp.JUDGES, facts)), lost)

    def test_none_one_two(self):
        bad = {**GOOD, 'repeat_share': 0.87}
        for facts, end in (((bad, bad), 'no usable panel'), ((GOOD, bad), 'one judge, reported alone'),
                           ((bad, GOOD), 'one judge, reported alone'), ((GOOD, GOOD), 'a panel of two')):
            got = self.end(*facts)
            self.assertEqual(got['end'], end)
            self.assertEqual(got['judges'], [j for j, f in zip(exp.JUDGES, facts) if f is GOOD])
        self.assertEqual(exp.ENDS, ('no usable panel', 'one judge, reported alone', 'a panel of two'))  # and no other end

    def test_each_check_alone_fails_a_judge(self):
        for key, value, name in (('trial_parsed', 14, 'trial'), ('rule_share', 71 / 84, 'rule check'),
                                 ('repeat_share', 52 / 60, 'repeat check')):
            got = self.end({**GOOD, key: value}, GOOD)
            self.assertEqual((got['end'], got['failed']), ('one judge, reported alone', {'deepseek': [name]}))
        for key, value in (('trial_parsed', 15), ('rule_share', 72 / 84), ('repeat_share', 53 / 60)):
            self.assertEqual(self.end({**GOOD, key: value}, GOOD)['end'], 'a panel of two')

    def test_a_figure_that_cannot_be_computed_fails_the_judge(self):
        for key in GOOD:
            for value in (None, float('nan'), float('inf'), 'x', True):
                got = self.end({**GOOD, key: value}, GOOD)
                self.assertEqual(got['judges'], ['minimax'], (key, value))
        self.assertEqual(self.end({}, {})['end'], 'no usable panel')
        self.assertEqual(exp.outcome({})['end'], 'no usable panel')
        self.assertEqual(self.end({**GOOD, 'trial_parsed': 15, 'trial_calls': 15}, GOOD)['end'],
                         'one judge, reported alone')

    def test_a_judge_lost_after_admission_no_longer_counts(self):
        got = self.end(GOOD, GOOD, lost=['minimax'])
        self.assertEqual((got['end'], got['lost']), ('one judge, reported alone', ['minimax']))
        self.assertEqual(self.end(GOOD, GOOD, lost=list(exp.JUDGES))['end'], 'no usable panel')

    def test_it_names_no_wording(self):
        text = json.dumps([self.end(GOOD, GOOD), self.end({}, {})])
        for word in ('wording', 'frozen', 'arm'):
            self.assertNotIn(word, text)


# --- what MV-127 chose ---------------------------------------------------------------------------------------------

class Choice(World):
    def test_every_end_of_mv127(self):
        with self.assertRaises(SystemExit):
            exp.mv127_end(self.mv127)
        self.decide('invalid-round-1.json', status='repair_round_1', frozen=None, repair=['qwen'])
        with self.assertRaises(SystemExit):
            exp.mv127_end(self.mv127)
        self.decide('invalid-round-1-after-repair.json', status='not_measured', frozen='M')
        self.assertEqual(exp.mv127_end(self.mv127), dict(chosen='M', read_on_round_1='M', status='not_measured'))
        self.decide('results-round-1.json', status='frozen', frozen='C')
        self.assertEqual(exp.mv127_end(self.mv127)['chosen'], 'C')

    def test_round_2(self):
        self.decide('results-round-1.json', status='round_2', frozen=None, best='C')
        with self.assertRaises(SystemExit):
            exp.mv127_end(self.mv127)
        self.assertEqual(exp.mv127_end(self.mv127, 'round-2-not-approved'),
                         dict(chosen='C', read_on_round_1='C', status='round-2-not-approved'))
        with self.assertRaises(SystemExit):  # it was not read yet
            exp.mv127_end(self.mv127, 'round-2-not-measured')
        self.decide('results-round-2.json', status='frozen', frozen='C2')
        self.assertEqual(exp.mv127_end(self.mv127), dict(chosen='C2', read_on_round_1='C', status='frozen'))
        self.assertEqual(exp.mv127_end(self.mv127, 'round-2-not-measured'),
                         dict(chosen='C', read_on_round_1='C', status='round-2-not-measured'))
        with self.assertRaises(SystemExit):  # it was read, so it was approved
            exp.mv127_end(self.mv127, 'round-2-not-approved')

    def test_the_planner_can_rule_a_round_not_measured_whatever_its_file_says(self):
        # D-143 item 2: the file of round 1 may name any wording; the round then ends with M (D-140 item 4).
        with self.assertRaises(SystemExit):
            exp.mv127_end(self.mv127, 'round-1-not-measured')
        for said in (dict(status='frozen', frozen='C'), dict(status='round_2', frozen=None, best='C')):
            self.decide('results-round-1.json', **said)
            self.assertEqual(exp.mv127_end(self.mv127, 'round-1-not-measured'),
                             dict(chosen='M', read_on_round_1='M', status='round-1-not-measured'))
        self.decide('results-round-1.json', status='frozen', frozen='C')
        for ruling in ('round-2-not-approved', 'round-2-not-measured'):
            with self.assertRaises(SystemExit):  # there was no round 2
                exp.mv127_end(self.mv127, ruling)

    def test_a_ruling_after_the_first_request_is_refused_not_ignored(self):
        self.freeze()
        self.admit()
        self.local_round()
        self.decide('results-round-1.json', status='frozen', frozen='C')
        self.command('uses', '--allow-cloud', '--ruling', 'round-1-not-measured')
        held = (self.paths.out / 'choice.json').read_bytes()
        self.assertEqual(json.loads(held)['chosen'], 'M')
        self.command('uses', '--allow-cloud')  # goes on with the choice as made
        self.command('uses', '--allow-cloud', '--ruling', 'round-1-not-measured')
        self.assertEqual((self.paths.out / 'choice.json').read_bytes(), held)
        (self.paths.out / 'choice.json').write_bytes(d132._json_bytes(dict(chosen='C', read_on_round_1='C', status='frozen')))
        with self.assertRaises(SystemExit):
            self.command('uses', '--allow-cloud', '--ruling', 'round-1-not-measured')

    def test_mv127_takes_nothing_from_this_row(self):
        tree = ast.parse(inspect.getsource(d132))
        names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        self.assertNotIn('d138_outside_judges', names)
        self.assertNotIn('d138', inspect.getsource(d132))
        self.assertNotIn('mv132', inspect.getsource(d132))
        self.assertEqual(list(inspect.signature(d132.decide).parameters), ['one', 'two'])
        arm = dict(passed=True, states=dict.fromkeys(ROLES, 'pass'), fell=[], kappa=dict.fromkeys(ROLES, 0.7),
                   pair={r: ([r, 'other'], 0.1) for r in ROLES})
        one = dict(valid=True, C=arm, M=arm, c_minus_m_low=0.0)
        before = d132.decide(copy.deepcopy(one))
        self.freeze()
        self.admit()
        self.local_round()
        files = {p.name: p.read_bytes() for p in self.mv127.rglob('*') if p.is_file()}
        self.command('uses', '--allow-cloud')
        self.command('score-uses')
        self.assertEqual(d132.decide(one), before)
        self.assertEqual({p.name: p.read_bytes() for p in self.mv127.rglob('*') if p.is_file()}, files)

    def test_what_this_row_says_does_not_move_the_choice(self):
        self.decide('results-round-1.json', status='frozen', frozen='C')
        self.paths.out.mkdir(exist_ok=True)
        (self.paths.out / 'results.json').write_text(json.dumps({'decision': {'status': 'frozen', 'frozen': 'P'}}))
        self.assertEqual(exp.mv127_end(self.mv127)['chosen'], 'C')


# --- which sentences -----------------------------------------------------------------------------------------------

class Picks(unittest.TestCase):
    def setUp(self):
        self.order = [[f'd{i % 4}', 's', i] for i in range(80)]
        self.key = lambda p: (p[0], p[1], p[2])
        self.gemma = {self.key(p): 1 for p in self.order}
        self.qwen = {self.key(p): 2 if p[2] % 5 == 0 else 1 for p in self.order}

    def test_as_many_agreed_as_disputed_and_from_the_same_documents(self):
        got = exp.pick_two(self.order, self.gemma, self.qwen, 10)
        self.assertEqual(len(got), 10)
        for pair in got:
            self.assertEqual(sorted(x['group'] for x in pair), ['agreed', 'disputed'])
            self.assertEqual(pair[0]['place'][0], pair[1]['place'][0])
            for x in pair:
                self.assertEqual(x['group'] == 'disputed', x['gemma'] != x['qwen'])
        places = [tuple(x['place']) for pair in got for x in pair]
        self.assertEqual(len(set(places)), 20)
        self.assertEqual({p[0]['group'] for p in got}, {'agreed', 'disputed'})  # the order inside a pair is mixed
        self.assertEqual(got, exp.pick_two(self.order, self.gemma, self.qwen, 10))

    def test_a_shorter_draw_is_the_start_of_a_longer_one(self):
        self.assertEqual(exp.pick_two(self.order, self.gemma, self.qwen, 10)[:4],
                         exp.pick_two(self.order, self.gemma, self.qwen, 4))

    def test_unanswered_sentences_are_never_picked_and_too_few_give_fewer(self):
        self.gemma[self.key(self.order[0])] = -1
        got = exp.pick_two(self.order, self.gemma, self.qwen, 50)
        self.assertEqual(len(got), 15)
        self.assertNotIn(self.order[0], [x['place'] for pair in got for x in pair])
        self.assertEqual(exp.pick_two(self.order, self.gemma, self.gemma, 10), [])


class Windows(unittest.TestCase):
    def test_the_limits_move_by_five_and_every_sentence_is_read_once(self):
        self.assertEqual(exp.windows(10, 20, 40), [(5, 15), (15, 25)])
        self.assertEqual(exp.windows(0, 10, 10), [(0, 5), (5, 10)])
        self.assertEqual(exp.windows(20, 24, 24), [(15, 24)])
        self.assertEqual(exp.windows(0, 4, 4), [])  # the same limits again would show nothing
        for start, end, n in ((10, 20, 40), (0, 10, 12), (30, 33, 33), (7, 17, 18)):
            got = [i for a, b in exp.windows(start, end, n) for i in range(a, b)]
            self.assertEqual(len(got), len(set(got)))
            self.assertLessEqual(set(range(start, end)), set(got))
            self.assertNotIn((start, end), exp.windows(start, end, n))


# --- the freeze ----------------------------------------------------------------------------------------------------

class Freeze(World):
    def test_a_second_freeze_is_byte_identical_and_verify_holds(self):
        self.freeze()
        first = {p: p.read_bytes() for p in (self.paths.record, self.paths.out / 'plan.json')}
        self.freeze()
        self.assertEqual({p: p.read_bytes() for p in first}, first)
        self.assertTrue(self.command('verify-freeze')['ok'])

    def test_the_freeze_sends_nothing(self):
        net = Net()
        self.command('freeze', net=net)
        self.assertEqual(net.sent, [])
        held = json.loads(self.paths.record.read_text())
        self.assertEqual((held['requests_sent'], held['cloud_spend_usd'], held['step2_run']), (0, 0.0, False))

    def test_the_record_holds_no_text_and_no_document_id(self):
        self.freeze()
        text = self.paths.record.read_text()
        for s in (*self.sections, _private_row()):
            self.assertNotIn(s['doc'], text)
            self.assertFalse(set(d114._word_ngrams(' '.join(d132._frames(s)))) & set(d114._word_ngrams(text)))

    def test_the_sample_is_mv127s(self):
        got = self.freeze()
        held = json.loads(self.paths.record.read_text())
        sha = hashlib.sha256((self.mv127 / 'round-1.jsonl').read_bytes()).hexdigest()
        self.assertEqual(held['sample']['round_1_sha256'], sha)
        self.assertEqual(held['sample']['refused_private_rows'], 1)
        self.assertEqual(got['sample']['public_sentences'], 240)
        (self.mv127 / 'round-1.jsonl').write_bytes(d132.row_bytes(self.rows[:-1]))
        with self.assertRaises(SystemExit):
            self.freeze()

    def test_other_counts_are_refused(self):
        with mock.patch.object(exp, 'EXPECTED', {'arxiv': [1, 1, 1]}), self.assertRaises(SystemExit):
            self.freeze()

    def test_the_spent_money_is_checked_against_ood05s_ledger(self):
        self.paths.ood05_ledger.write_text('{"event": "settle", "id": 1, "usd": 4.0}\n')
        with self.assertRaises(SystemExit):
            self.freeze()

    def test_the_plan(self):
        self.freeze()
        plan = json.loads((self.paths.out / 'plan.json').read_text())
        self.assertEqual((len(plan['trial']), len(plan['repeat']), len(plan['order'])), (16, self.REPEAT, 240))
        self.assertFalse({tuple(x) for x in plan['trial']} & {tuple(x) for x in plan['repeat']})
        self.assertEqual(len({tuple(x) for x in plan['order']}), 240)
        self.assertEqual(len({x[0] for x in plan['order'][:12]}), 12)  # any start of the order is even over documents
        self.assertTrue(all(x[0].startswith('ood_') for x in plan['trial'] + plan['repeat']))

    def test_verify_refuses_a_change(self):
        self.freeze()
        with mock.patch.object(exp, 'MAX_TOKENS', 999), self.assertRaises(SystemExit):
            self.command('verify-freeze')
        (self.paths.out / 'plan.json').write_text('{}')
        with self.assertRaises(SystemExit):
            self.command('verify-freeze')

    def test_the_cost_table_says_what_200_would_cost(self):
        self.freeze()
        table = json.loads(self.paths.record.read_text())['budget']['if_admitted']
        self.assertEqual([x['judges'] for x in table], [['deepseek', 'minimax'], ['deepseek'], ['minimax']])
        for x in table:
            self.assertEqual(set(x), {'judges', 'left_after_admission_usd', 'use_one_fits', 'use_one_200_usd', 'use_two_usd',
                                      'row_total_for_200_usd'})
            self.assertGreaterEqual(x['use_one_fits'], 0)

    def test_the_record_names_the_guards_files_the_limits_left_and_what_binds_the_next_steps(self):
        self.freeze()
        held = json.loads(self.paths.record.read_text())
        self.assertIn('D-145', held['decision'])
        guard = held['private_text_guard']
        self.assertEqual(guard['private_rows'], {'round-1.jsonl': 1, 'round-2.jsonl': 1})
        self.assertEqual(guard['sha256'], json.loads(self.paths.d132_record.read_text())['sha256'])
        self.assertEqual(len(held['limits_left_by_d145']), 3)
        self.assertEqual(set(held['binds']), {'step_2a', 'step_2b', 'local'})
        tracked = json.loads(exp.Paths().record.read_text())
        self.assertEqual(tracked['private_text_guard']['private_rows'], {'round-1.jsonl': 24, 'round-2.jsonl': 26})

    def test_the_tracked_record_fits_200_sentences_with_both_judges(self):
        held = json.loads(exp.Paths().record.read_text())
        self.assertEqual((list(held['judges']), held['ends']), (['deepseek', 'minimax'], list(exp.ENDS)))
        both = held['budget']['if_admitted'][0]
        self.assertEqual((both['judges'], both['use_one_fits']), (['deepseek', 'minimax'], 200))
        self.assertLessEqual(both['row_total_for_200_usd'], exp.ROW_USD)

    def test_kimi_is_left_out_and_the_record_says_why_and_what_is_lost(self):
        # D-144: no request, no key looked up, no price, cap or command.
        with mock.patch.object(exp.tb, '_load_api_key', return_value=KEY) as looked:
            exp.load_keys(self.paths)
        self.assertEqual([c.args[0] for c in looked.call_args_list], ['DEEPSEEK_API_KEY', 'MINIMAX_API_KEY'])
        self.freeze()
        held = json.loads(self.paths.record.read_text())
        why = held.pop('left_out')
        for said in ('kimi-k2.6', 'D-144', 'USD', 'retire', 'one judge pair', 'DeepSeek labelled the public top-up'):
            self.assertIn(said, why)
        self.assertIsNone(re.search('kimi|moonshot', json.dumps(held), re.I))

    def test_the_commands_name_their_condition_its_check_and_a_lease(self):
        its = exp.step2_commands()
        self.assertEqual([x['step'] for x in its][:2], ['2a', '2a'])
        for x in its:
            self.assertTrue(x['condition'] and x['check'])
            self.assertIn('gq run -c ', x['command'])
            self.assertIn('embed-write MV-132', x['command'])
            if 'unload' not in x['command']:
                self.assertIn('OPENBLAS_NUM_THREADS=', x['command'])
        self.assertEqual(sum('--allow-cloud' in x['command'] for x in its), 2)

    def test_a_local_command_claims_the_card_its_own_check_accepts(self):
        # D-142: the lease returns the claimed name, and the plain one is refused before any request.
        its = [x['command'] for x in exp.step2_commands() if ' local --reader ' in x['command']]
        claims = {re.search(r'--reader (\w+)', c)[1]: re.findall(r' -c llm=(\S+)', c) for c in its}
        self.assertEqual(claims, {'qwen': ['c0.qwen3.8-27b-hq'], 'gemma': ['c2.gemma-26b']})
        for who, (model,) in claims.items():
            self.assertEqual(d132.check_model(who, model), model)
            with self.assertRaises(SystemExit):
                d132.check_model(who, d132.READERS[who])


# --- an agreement needs answers behind it (D-145, M2) -----------------------------------------------------------------

class Answers(unittest.TestCase):
    """``score_one`` on invented answers: ``n`` sentences that every judge has read, some of them without a role."""

    def score(self, n=100, judge=None, local=None):
        """``judge`` / ``local``: {(name, wording): sentences without a role}; a judge is unclear there, a reader silent."""
        places = [[f'd{i % 10}', 's', i] for i in range(n)]
        blocks = [exp._jobs('one', [p], 'P', range(3)) + exp._jobs('one', [p], 'M', range(3)) for p in places]
        done = {j: {x['job_key']: dict(label=x['read'] + 1 if x['place'][2] in (judge or {}).get((j, x['wording']), ())
                                       else x['place'][2] % 8 + 1) for b in blocks for x in b} for j in exp.JUDGES}
        held = {w: {who: {tuple(p): -1 if p[2] in (local or {}).get((who, w), ()) else p[2] % 8 + 1 for p in places}
                    for who in d132.READERS} for w in 'PM'}
        with mock.patch.object(exp, 'DRAWS', 20):
            return exp.score_one({p[0]: 'arxiv' for p in places}, blocks, done, dict(chosen='M'), held)

    def figures(self, got):
        its = dict(got['pairs'], each_other=got['judges_with_each_other'], beside=got['judges_with_local_readers'])
        for x in its.values():  # the counts always, the figure only if it is measured
            self.assertEqual('kappa' in json.dumps(x), x['measured'])
            self.assertTrue(x['measured'] or x['why'].startswith('not measured'))
            self.assertEqual(x['sentences'] + x['without_a_role'], got['sentences'])
        return {k for k, x in its.items() if not x['measured']}

    def test_the_bar_for_a_judge_just_below_at_and_above(self):
        for missing, out in ((6, {'deepseek+minimax', 'minimax+gemma', 'minimax+qwen', 'each_other', 'beside'}), (5, set()),
                             (4, set())):
            for wording in 'PM':
                got = self.score(judge={('minimax', wording): range(missing)})
                self.assertEqual(self.figures(got), out, (missing, wording))
                self.assertEqual(got['pairs']['deepseek+minimax']['answered'], dict(deepseek=100, minimax=100 - missing))
                self.assertTrue(got['measured'])  # the other judge's figures stand

    def test_the_bar_for_a_local_reader_just_below_at_and_above(self):
        for missing, out in ((6, {'deepseek+gemma', 'minimax+gemma', 'gemma+qwen', 'beside'}), (5, set()), (4, set())):
            got = self.score(local={('gemma', 'M'): range(missing)})
            self.assertEqual(self.figures(got), out, missing)
            self.assertEqual(got['judges_with_local_readers']['answered']['gemma'], 100 - missing)

    def test_a_rater_needs_its_roles_under_both_wordings_that_are_compared(self):
        got = self.score(judge={('minimax', 'P'): range(3), ('minimax', 'M'): range(3, 6)})
        self.assertIn('each_other', self.figures(got))

    def test_the_floor_is_counted_on_the_sentences_with_a_role_from_every_rater(self):
        # 41 of 43 each is above 95 %, but only 39 sentences are common.
        got = self.score(43, judge={('deepseek', 'P'): (0, 1), ('minimax', 'P'): (2, 3)})
        self.assertEqual(self.figures(got), {'deepseek+minimax', 'each_other', 'beside'})
        self.assertEqual(got['judges_with_each_other']['sentences'], 39)
        self.assertEqual(self.figures(self.score(42, judge={('minimax', 'P'): (2, 3)})), set())

    def test_the_bar_and_what_it_is_counted_on_stand_in_the_record(self):
        held = json.loads(exp.Paths().record.read_text())['uses']
        self.assertEqual((held['one_sentences_least'], held['one_roles_least_percent']), (40, 95))
        for said in ('every rater', 'unclear', 'sentences that every judge has read', 'not measured'):
            self.assertIn(said, held['one_figure_needs'])


# --- the whole of Step 2 -------------------------------------------------------------------------------------------

class LocalFake:
    """A local reader that answers every sentence, another way when its neighbours change."""
    def __init__(self):
        self.calls = []

    def probe_model(self, alias):
        return {'max_model_len': 32768}

    def chat(self, alias, prompt, *, max_tokens, timeout):
        self.calls.append(prompt)
        n = sum('SENTENCE:' in line for line in prompt.rsplit('Sentences to label:', 1)[1].splitlines())
        return {'text': '\n'.join(f'{i}: {ROLES[0]}' for i in range(1, n + 1)), 'finish_reason': 'stop', 'cut': False,
                'seconds': 0.0, 'model': 'qwen3.8-27b' if 'qwen' in alias else alias}


class Step2(World):
    def test_a_panel_of_two_to_the_end(self):
        self.freeze()
        net = Net()
        got = self.admit(net)
        self.assertEqual((got['end'], got['judges']), ('a panel of two', list(exp.JUDGES)))
        self.assertEqual(len(net.sent), 2 * (16 + 84 * 3 + self.REPEAT * 6))
        self.assertTrue(all('How to label:' in p for p in net.prompts()))  # admission uses wording C
        self.local_round()
        net = Net()
        self.command('uses', '--allow-cloud', net=net)
        self.assertEqual(len(net.sent), 2 * 3 * (self.ONE * 2 + self.PAIRS * 2))
        self.command('score-uses')
        res = self.results()
        self.assertEqual(res['end'], 'a panel of two')
        one = res['use_one']
        self.assertEqual((one['sentences'], one['below_200']), (self.ONE, True))
        self.assertEqual(sorted(one['pairs']), sorted([
            'deepseek+minimax', 'gemma+qwen', *(f'{j}+{r}' for j in exp.JUDGES for r in d132.READERS)]))
        self.assertEqual(one['pairs']['deepseek+minimax']['present']['kappa'], 1.0)
        self.assertEqual(one['judges_with_each_other']['difference'], 0.0)
        for j in exp.JUDGES:
            two = res['use_two']['judges'][j]
            self.assertEqual(sum(two['disputed'].values()), self.PAIRS)
            self.assertEqual(sum(two['agreed'].values()), self.PAIRS)
        self.assertGreater(res['money']['spent_usd'], 0)
        self.assertEqual(set(res['tokens']), set(exp.JUDGES))
        self.assertGreater(res['tokens']['minimax']['prompt_tokens'], 0)
        for limit in ('not the truth', 'private text', 'steadiness'):
            self.assertIn(limit, ' '.join(res['limits']))

    def test_one_judge_is_reported_alone_and_never_called_a_panel(self):
        self.freeze()
        wobbly = Net(lambda judge, prompt, k: right(prompt) if judge == 'minimax' or target(prompt) in RIGHT
                     else f'1: {ROLES[k % 8]}')
        got = self.admit(wobbly)
        self.assertEqual((got['end'], got['judges']), ('one judge, reported alone', ['minimax']))
        self.assertNotIn('panel', json.dumps(got).lower())
        self.local_round()
        net = Net()
        self.command('uses', '--allow-cloud', net=net)
        self.assertEqual({j for j, _, _ in net.sent}, {'minimax'})
        shown = self.command('score-uses')
        res = self.results()
        self.assertNotIn('panel', json.dumps([res, shown]).lower())
        self.assertEqual(sorted(res['use_one']['pairs']), ['gemma+qwen', 'minimax+gemma', 'minimax+qwen'])
        self.assertIsNone(res['use_one']['judges_with_each_other'])

    def test_no_judge_ends_the_row(self):
        self.freeze()
        net = Net(lambda *a: 'I cannot say.')
        got = self.admit(net)
        self.assertEqual(got['end'], 'no usable panel')
        self.assertEqual(len(net.sent), 32)  # a judge that fails a check is asked nothing more
        self.assertEqual(got['figures']['minimax']['trial_parsed'], 0)
        self.local_round()
        with self.assertRaises(SystemExit):
            self.command('uses', '--allow-cloud')

    def test_the_rule_check_fails_a_judge_and_its_repeat_is_not_asked(self):
        self.freeze()
        net = Net(lambda judge, prompt, k: f'1: {ROLES[0]}' if judge == 'minimax' else right(prompt))
        got = self.admit(net)
        self.assertEqual((got['end'], got['failed']), ('one judge, reported alone', {'minimax': ['rule check', 'repeat check']}))
        self.assertEqual(len(net.prompts('minimax')), 16 + 84 * 3)
        self.assertIsNone(got['figures']['minimax']['repeat_share'])
        self.assertIn('single_read_share', got['figures']['deepseek'])

    def test_resume_after_a_kill_asks_only_what_is_open(self):
        self.freeze()

        class Kill(BaseException):
            pass
        lock, left = threading.Lock(), [450]

        def die(*a):
            with lock:
                left[0] -= 1
                if left[0] < 0:
                    raise Kill
        first = Net()
        first.fail = die
        real = first.open

        def opened(*a):
            return real(*a)
        first.open = opened
        with self.assertRaises(Kill):
            self.command('admission', '--allow-cloud', net=first)
        with self.assertRaises(SystemExit):
            self.command('score-admission')  # not finished
        for p in (self.paths.out / 'run').glob('*.jsonl'):
            with p.open('a') as f:
                f.write('{"event": "job", "key": "rep')
        second, third = Net(), Net()
        self.command('admission', '--allow-cloud', net=second)
        done = 2 * (16 + 84 * 3 + self.REPEAT * 6)
        self.assertTrue(done <= len(second.sent) + 450 <= done + 2)
        self.command('admission', '--allow-cloud', net=third)
        self.assertEqual(third.sent, [])
        self.assertEqual(self.command('score-admission')['end'], 'a panel of two')

    def test_a_cut_reply_is_asked_again_and_counts_as_a_failed_trial_call(self):
        self.freeze()
        cut = {'choices': [dict(finish_reason='length', message=dict(content='1: '))]}
        net = Net(fail=lambda judge, prompt, k: cut if k == 1 else None)
        got = self.admit(net)
        self.assertEqual(got['figures']['minimax']['trial_parsed'], 0)  # one attempt each, no second chance
        only_rule = Net(fail=lambda judge, prompt, k: cut if k == 1 and target(prompt) in RIGHT else None)
        self.tearDownFiles()
        self.freeze()
        got = self.admit(only_rule)
        self.assertEqual(got['end'], 'a panel of two')
        self.assertEqual(len(only_rule.sent), 2 * (16 + 84 * 4 + self.REPEAT * 6))

    def tearDownFiles(self):
        for p in sorted(self.paths.out.rglob('*'), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()

    def test_money_gone_in_admission_fails_the_judge_and_the_others_go_on(self):
        self.freeze()
        held = json.loads(self.paths.record.read_text())
        held['budget']['admission']['minimax']['cap_usd'] = 0.2
        with mock.patch.object(exp, 'verify_freeze', return_value={'ok': True}):
            self.paths.record.write_text(json.dumps(held))
            got = self.admit()
        self.assertEqual((got['end'], got['judges']), ('one judge, reported alone', ['deepseek']))
        self.assertEqual(got['stops'], {'minimax': 'money'})

    def test_money_gone_in_the_middle_of_use_one_keeps_the_even_start(self):
        self.freeze()
        self.admit()
        self.local_round()
        spent = exp.Ledger(self.paths.out / 'ledger.jsonl', {}).spent
        with mock.patch.object(exp, 'ROW_USD', spent + 0.5), mock.patch.object(exp, 'verify_freeze'):
            self.command('uses', '--allow-cloud')
            again = Net()
            self.command('uses', '--allow-cloud', net=again)
            self.assertEqual(again.sent, [])  # ended, not open
            self.command('score-uses')
            self.assertLessEqual(exp.Ledger(self.paths.out / 'ledger.jsonl', {}).spent, spent + 0.5)
        res = self.results()
        self.assertEqual(res['end'], 'a panel of two')
        self.assertTrue(0 < res['use_one']['sentences'] < self.ONE)
        self.assertEqual(res['use_one']['stopped_by'], 'money')
        self.assertGreater(res['use_two']['pairs'], 0)  # a fifth is kept for it

    def test_almost_no_money_left_gives_no_figure(self):
        self.freeze()
        self.admit()
        self.local_round()
        spent = exp.Ledger(self.paths.out / 'ledger.jsonl', {}).spent
        with mock.patch.object(exp, 'ROW_USD', spent + 0.01), mock.patch.object(exp, 'verify_freeze'):
            self.command('uses', '--allow-cloud')
            self.command('score-uses')
        res = self.results()
        self.assertEqual(res['end'], 'a panel of two')
        self.assertEqual((res['use_one']['measured'], res['use_two']['measured']), (False, False))
        self.assertNotIn('kappa', json.dumps(res['use_one']))

    def test_a_judge_the_provider_refuses_stops_and_can_be_closed(self):
        self.freeze()
        net = Net(fail=lambda judge, prompt, k: http_error(404) if judge == 'minimax' else None)
        self.command('admission', '--allow-cloud', net=net)
        self.assertEqual(len(net.prompts('minimax')), 1)
        with self.assertRaises(SystemExit):
            self.command('score-admission')
        got = self.command('score-admission', '--close')
        self.assertEqual((got['end'], got['stops']), ('one judge, reported alone', {'minimax': 'provider: http 404'}))
        with self.assertRaises(SystemExit):  # a closed admission is not opened again
            self.command('admission', '--allow-cloud')

    def test_a_judge_lost_in_use_one_is_left_out_everywhere(self):
        self.freeze()
        self.admit()
        self.local_round()
        calls = []

        def gone(judge, prompt, k):
            if judge == 'minimax':
                calls.append(1)
                return http_error(404) if len(calls) > 20 else None
        self.command('uses', '--allow-cloud', net=Net(fail=gone))
        with self.assertRaises(SystemExit):
            self.command('score-uses')
        with self.assertRaises(SystemExit):  # only a judge that its provider stopped can be given up
            self.command('uses', '--allow-cloud', '--lost', 'deepseek')
        net = Net()
        self.command('uses', '--allow-cloud', '--lost', 'minimax', net=net)
        self.assertNotIn('minimax', {j for j, _, _ in net.sent})
        self.command('score-uses')
        res = self.results()
        self.assertEqual((res['end'], res['lost']), ('one judge, reported alone', ['minimax']))
        self.assertNotIn('panel', json.dumps(res).lower())
        self.assertEqual(res['use_one']['sentences'], self.ONE)
        self.assertNotIn('minimax', json.dumps([res['use_one'], res['use_two']]))

    # --- D-145: the minor points -------------------------------------------------------------------------------------

    def ready(self):
        self.freeze()
        self.admit()
        self.local_round()

    def gone(self, *judges, after=20):
        """Both judges answer ``after`` requests; then the provider of each of ``judges`` refuses for good."""
        calls = Counter()

        def fail(judge, prompt, k):
            calls[judge] += 1
            return http_error(404) if judge in judges and calls[judge] > after else None
        return Net(fail=fail)

    def stops(self):
        return self.paths.out / 'run' / 'stops.jsonl'

    def test_three_of_thirteen_answered_gives_no_agreement(self):
        self.ready()  # the auditor's case: three attempts a silent sentence, so the money ends after 13
        rows = exp.Public(self.paths.public).sections
        order = json.loads((self.paths.out / 'plan.json').read_text())['order'][:self.ONE]
        silent = {d132._frames(rows[d, s])[i] for d, s, i in order[3:]}
        self.command('uses', '--allow-cloud', net=Net(
            lambda judge, prompt, k: 'I cannot say.' if target(prompt) in silent else right(prompt)))
        self.command('score-uses')
        one = self.results()['use_one']
        self.assertEqual((one['sentences'], one['measured']), (13, False))
        both = one['judges_with_each_other']
        self.assertEqual((both['measured'], both['sentences'], both['answered']), (False, 3, dict(deepseek=3, minimax=3)))
        self.assertNotIn('kappa', json.dumps([both, one['judges_with_local_readers']]))

    def test_a_cut_last_line_of_the_stops_is_dropped_and_said(self):
        self.ready()
        self.command('uses', '--allow-cloud', net=self.gone('minimax'))

        def tear():
            with self.stops().open('a') as f:
                f.write('{"phase": "one", "judge": "mini')
        tear()
        with self.assertWarnsRegex(UserWarning, 'stops.jsonl'), self.assertRaisesRegex(SystemExit, 'not finished'):
            self.command('score-uses')
        with self.assertWarnsRegex(UserWarning, 'stops.jsonl'):
            self.command('uses', '--allow-cloud', '--lost', 'minimax')
        self.assertTrue(all(json.loads(x) for x in self.stops().read_text().splitlines()))  # nothing was glued to it
        tear()
        with self.assertWarnsRegex(UserWarning, 'stops.jsonl'):
            self.command('uses', '--allow-cloud')
        tear()
        with self.assertWarnsRegex(UserWarning, 'stops.jsonl'):
            self.command('score-uses')
        self.assertEqual((self.results()['end'], self.results()['lost']), ('one judge, reported alone', ['minimax']))

    def test_a_judge_that_stopped_does_not_count_after_close(self):
        self.ready()
        self.command('uses', '--allow-cloud', net=self.gone('minimax', after=70))
        self.command('score-uses', '--close')
        res = self.results()
        self.assertEqual((res['end'], res['judges'], res['lost']), ('one judge, reported alone', ['deepseek'], ['minimax']))
        self.assertNotIn('panel', json.dumps(res).lower())
        self.assertNotIn('minimax', json.dumps([res['use_one'], res['use_two']]))
        self.assertEqual(res['use_one']['stopped_by'], 'given up')

    def test_close_after_a_kill_keeps_both_judges(self):
        self.ready()

        class Kill(BaseException):
            pass
        net = Net()
        net.fail = lambda *a: (_ for _ in ()).throw(Kill()) if len(net.sent) > 150 else None
        with self.assertRaises(Kill):
            self.command('uses', '--allow-cloud', net=net)
        self.command('score-uses', '--close')  # nobody's provider stopped: an even, smaller sample of both
        self.assertEqual((self.results()['end'], self.results()['lost']), ('a panel of two', []))

    def test_both_judges_lost_still_writes_a_result_with_the_money(self):
        for way in ('close', 'lost'):
            with self.subTest(way):
                self.tearDownFiles()
                self.ready()
                self.command('uses', '--allow-cloud', net=self.gone('minimax', 'deepseek'))
                if way == 'close':
                    self.command('score-uses', '--close')
                else:
                    self.command('uses', '--allow-cloud', '--lost', 'minimax', net=self.gone('deepseek', after=0))
                    net = Net()
                    with self.assertRaisesRegex(SystemExit, 'score-uses'):
                        self.command('uses', '--allow-cloud', '--lost', 'deepseek', net=net)
                    self.assertEqual(net.sent, [])
                    self.command('score-uses')
                res = self.results()
                self.assertEqual((res['end'], res['judges'], res['lost']), ('no usable panel', [], list(exp.JUDGES)[:2]))
                self.assertEqual((res['use_one']['measured'], res['use_two']['measured']), (False, False))
                self.assertGreater(res['money']['by_phase']['one'], 0)
                self.assertEqual(res['money']['spent_usd'], round(
                    exp.Ledger(self.paths.out / 'ledger.jsonl', {}).spent, 6))

    def test_lost_is_refused_for_a_judge_that_came_back(self):
        self.ready()
        self.command('uses', '--allow-cloud', net=self.gone('minimax'))

        class Kill(BaseException):
            pass
        net = Net()
        net.fail = lambda *a: (_ for _ in ()).throw(Kill()) if len(net.sent) > 30 else None
        with self.assertRaises(Kill):  # its last run was cut, it did not end in a stop
            self.command('uses', '--allow-cloud', net=net)
        with self.assertRaisesRegex(SystemExit, 'minimax'):
            self.command('uses', '--allow-cloud', '--lost', 'minimax')
        self.command('uses', '--allow-cloud')  # it finishes
        with self.assertRaisesRegex(SystemExit, 'minimax'):
            self.command('uses', '--allow-cloud', '--lost', 'minimax')
        self.command('score-uses')
        self.assertEqual((self.results()['end'], self.results()['lost']), ('a panel of two', []))

    def test_lost_waits_for_a_run_that_is_still_going(self):
        self.ready()
        self.command('uses', '--allow-cloud', net=self.gone('minimax'))
        before = self.stops().read_bytes()
        with exp._alone(self.paths), self.assertRaises(SystemExit):
            self.command('uses', '--allow-cloud', '--lost', 'minimax')
        self.assertEqual(self.stops().read_bytes(), before)

    def test_a_resumed_local_reading_stays_on_its_card(self):
        self.freeze()
        self.local_round()
        for who, model in exp.LOCAL_CLAIMS.items():
            other = ('c0.' if model.startswith('c2.') else 'c2.') + model[3:]
            self.assertEqual(self.used(who), model)  # no line yet: the claimed name, so the unload works
            broken = LocalFake()
            broken.probe_model = mock.Mock(side_effect=SystemExit('the gateway is silent'))
            with mock.patch.object(d114, 'LocalClient', return_value=broken), self.assertRaises(SystemExit):
                self.command('local', '--reader', who, '--model', model)
            self.assertEqual(self.used(who), model)
            client = LocalFake()
            with mock.patch.object(d114, 'LocalClient', return_value=client):
                self.command('local', '--reader', who, '--model', model)
                asked = len(client.calls)
                with self.assertRaisesRegex(SystemExit, re.escape(model)):
                    self.command('local', '--reader', who, '--model', other)
            self.assertEqual(len(client.calls), asked)
            self.assertEqual(self.used(who), model)

    def used(self, who):
        screen = io.StringIO()
        with contextlib.redirect_stdout(screen):
            exp.main(['used-model', '--reader', who])
        return screen.getvalue().strip()

    def test_five_dead_requests_in_a_row_stop_a_judge_without_a_verdict(self):
        self.freeze()
        net = Net(fail=lambda judge, prompt, k: socket.gaierror() if judge == 'minimax' else None)
        self.command('admission', '--allow-cloud', net=net)
        self.assertEqual(len(net.prompts('minimax')), 1)  # this machine is offline: no call of the trial is spent
        got = self.admit(Net())
        self.assertEqual(got['end'], 'a panel of two')

    def test_one_refused_sentence_is_unanswered_and_does_not_stop_the_judge(self):
        self.freeze()
        one = next(iter(RIGHT))
        net = Net(fail=lambda judge, prompt, k: http_error(400) if target(prompt) == one else None)
        got = self.admit(net)
        self.assertEqual(got['end'], 'a panel of two')
        self.assertEqual(got['figures']['minimax']['rule_right'], 83)
        self.assertEqual(sum(target(p) == one for p in net.prompts('minimax')), 3)  # one attempt a read

    def test_uses_wait_for_admission_and_for_mv127s_choice(self):
        self.freeze()
        self.local_round()
        with self.assertRaises(SystemExit):
            self.command('uses', '--allow-cloud')
        self.admit()
        (self.mv127 / 'results-round-1.json').unlink()
        net = Net()
        with self.assertRaises(SystemExit):
            self.command('uses', '--allow-cloud', net=net)
        self.assertEqual(net.sent, [])

    def test_use_one_falls_away_if_the_present_wording_is_chosen(self):
        self.freeze()
        self.admit()
        self.local_round(frozen='P')
        net = Net()
        self.command('uses', '--allow-cloud', net=net)
        self.assertEqual(len(net.sent), 2 * 3 * self.PAIRS * 2)
        self.command('score-uses')
        res = self.results()
        self.assertEqual(res['use_one'], {'measured': False, 'why': 'the present wording was chosen: nothing to compare'})
        self.assertTrue(res['use_two']['measured'])

    def test_an_amended_wording_has_no_local_answers_on_round_1(self):
        self.freeze()
        self.admit()
        self.local_round(frozen=None, status='round_2', best='C')
        self.decide('results-round-2.json', status='frozen', frozen='C2')
        arms = d132.build_arms()
        arms['C2'] = copy.deepcopy(arms['C'])
        arms['C2']['roles'][0]['definition'] += ' Invented addition.'
        net = Net()
        with mock.patch.object(d132, '_arms_for', return_value=(arms, 'C')):
            self.command('uses', '--allow-cloud', net=net)
            self.command('score-uses')
        res = self.results()
        self.assertTrue(any('Invented addition.' in p for p in net.prompts()))
        self.assertIsNone(res['use_one']['pairs']['minimax+gemma']['chosen'])
        self.assertIsNotNone(res['use_one']['pairs']['minimax+gemma']['present'])
        self.assertIsNotNone(res['use_one']['pairs']['deepseek+minimax']['chosen'])
        self.assertEqual(res['mv127'], dict(chosen='C2', read_on_round_1='C', status='frozen'))
        self.assertFalse(any('Invented addition.' in p and 'two functions' in p for p in net.prompts()))

    def test_no_judge_sees_another_answer_or_the_group_of_a_sentence(self):
        self.freeze()
        net = Net()
        self.admit(net)
        self.local_round()
        self.command('uses', '--allow-cloud', net=net)
        arms = d132.build_arms()
        heads = {exp.head_of(w, arms, t) for w in 'PMC' for t in (False, True)}
        for prompt in set(net.prompts()):
            head = next(h for h in heads if prompt.startswith(h))
            self.assertIsNone(exp.TELLS.search(head))
            self.assertNotIn('disputed', prompt)
        by = {j: sorted(net.prompts(j)) for j in exp.JUDGES}
        self.assertEqual(by['deepseek'], by['minimax'])  # the same prompts for every judge
        self.assertTrue(all(len(b['messages']) == 1 for _, b, _ in net.sent))

    def test_the_result_says_nothing_about_which_wording_to_take(self):
        self.freeze()
        self.admit()
        self.local_round()
        self.command('uses', '--allow-cloud')
        self.command('score-uses')

        def keys(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    yield k
                    yield from keys(v)
            elif isinstance(x, list):
                for v in x:
                    yield from keys(v)
        self.assertFalse({'frozen', 'decision', 'best', 'winner', 'recommended'} & set(keys(self.results())))
        self.assertIn('decides nothing', self.results()['basis'])

    def test_the_local_reading_with_moved_limits(self):
        self.freeze()
        with self.assertRaises(SystemExit):  # MV-127's round 1 has not ended
            self.command('local', '--reader', 'gemma', '--model', 'c0.gemma-26b')
        self.local_round(answer=lambda who, task, text: 1)
        for who, model in d132.READERS.items():
            client = LocalFake()
            with mock.patch.object(d114, 'LocalClient', return_value=client):
                self.command('local', '--reader', who, '--model', f'c0.{model}')
                asked = len(client.calls)
                self.command('local', '--reader', who, '--model', f'c0.{model}')
            self.assertEqual(len(client.calls), asked)  # resumable
            self.assertEqual(asked, len(exp.local_jobs(self.rows)))
        self.command('score-local')
        res = json.loads((self.paths.out / 'local.json').read_text())
        for who in d132.READERS:
            self.assertEqual(res['readers'][who]['limits_moved'], 1.0)
            self.assertEqual(res['readers'][who]['same_limits'], 1.0)
            self.assertGreater(res['readers'][who]['sentences'], 0)
            self.assertEqual(res['readers'][who]['asked'], res['readers'][who]['sentences'])

    def test_a_share_of_few_answers_is_no_share(self):
        its = [('arxiv', True, True)] * 94 + [('arxiv', None, None)] * 6
        self.assertEqual(exp.local_shares(its), dict(asked=100, sentences=94, limits_moved=None, same_limits=None))
        self.assertEqual(exp.local_shares(its[1:94] + [('arxiv', False, True)] * 2 + its[-5:]),
                         dict(asked=100, sentences=95, limits_moved=93 / 95, same_limits=1.0))
        self.assertIsNone(exp.local_shares([])['limits_moved'])

    def test_the_local_tenth_is_mv127s_own_tenth(self):
        units = {j['unit'] for j in d132.build_jobs('round1', self.rows) if j['stage'] == 'again'}
        self.assertEqual({j['unit'] for j in exp.local_jobs(self.rows)}, units)


if __name__ == '__main__':
    unittest.main()
