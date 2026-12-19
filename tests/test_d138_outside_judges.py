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
PRIVATE_3 = 'Copper heron teapot ninety winter ladder fig.'  # in a section of the same document that no round holds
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
    """Stands where the network is. Records every byte that would leave and answers for every judge."""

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


def http_error(code, kind=None, wait=None):
    body = io.BytesIO(json.dumps({'error': {'type': kind, 'message': 'no'}}).encode()) if kind else None
    return urllib.error.HTTPError('https://x', code, 'no', {'Retry-After': wait} if wait else {}, body)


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
        (root / 'converted').mkdir()
        hidden = {name: d132._frames(_private_row(first)) for name, first in (
            ('Secret', PRIVATE), ('Secret as well', PRIVATE_2), ('Never drawn', PRIVATE_3))}
        (root / 'converted' / 'secret-doc').write_text(''.join(f'# {h}\n\n{" ".join(f)}\n\n' for h, f in hidden.items()))
        (root / 'frame.jsonl').write_bytes(d132.row_bytes(
            [dict(doc_id='secret-doc', text=x) for f in hidden.values() for x in f] + [dict(doc_id='other-doc', text='No.')]))
        self.private_inputs = root / 'frame.jsonl', root / 'converted'
        expected = {'arxiv': [8, 160, 8], 'gutenberg': [4, 80, 4], 'private': [1, 20, 1]}
        blocked = mock.Mock(side_effect=AssertionError('a socket was opened'))
        for patch in (mock.patch.object(exp, '_private_inputs', lambda paths: self.private_inputs),
                      mock.patch.object(exp, 'PATHS', self.paths), mock.patch.object(exp, 'EXPECTED', expected),
                      mock.patch.object(exp, 'ONE', self.ONE), mock.patch.object(exp, 'PAIRS', self.PAIRS),
                      mock.patch.object(exp, 'REPEAT', self.REPEAT),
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

    def read_uses(self, net=None, *more):
        one = self.command('use-one', '--allow-cloud', *more, net=net)
        return one, self.command('use-two', '--allow-cloud', *more, net=net)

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
    def test_three_judges_with_host_key_price_and_dated_source(self):
        self.assertEqual(list(exp.JUDGES), ['deepseek', 'minimax', 'kimi'])
        for x in exp.JUDGES.values():
            self.assertTrue(x['url'].startswith('https://' + x['host'] + '/'))
            self.assertEqual(x['body']['thinking'], {'type': 'disabled'})
            self.assertTrue(0 < x['usd']['hit'] < x['usd']['input'] < x['usd']['output'])
            self.assertTrue(x['sources'] and x['open'])
        self.assertEqual(exp.LOOKED_UP, '2026-12-19')
        self.assertEqual([x['model'] for x in exp.JUDGES.values()], ['deepseek-v4-pro', 'MiniMax-M3', 'kimi-k2.6'])
        self.assertEqual([x['body'].get('temperature') for x in exp.JUDGES.values()], [0, None, 0.6])  # None: fixed, not sent

    def test_bars_are_those_of_the_decisions(self):
        self.assertEqual(exp.BARS, dict(trial_parsed_least=15, trial_calls=16, rule_share_least=0.85,
                                        repeat_share_least=0.88))
        self.assertEqual((exp.READS, exp.ONE, exp.PAIRS, exp.ROW_USD, exp.CAP_TIMES), (3, 200, 40, 150.00, 3.0))
        self.assertFalse(hasattr(exp, 'CEILING_USD') or hasattr(exp, 'ONE_SHARE'))  # D-146: no project ceiling, no part for a use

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

    def test_an_amended_wording_with_a_private_sentence_of_any_section_sends_nothing(self):
        # D-145 and D-146: a sentence of round 1, of round 2, and of a section that neither round holds.
        self.freeze()
        self.admit()
        self.command('use-one', '--allow-cloud')
        self.local_round(frozen=None, status='round_2', best='C')
        self.decide('results-round-2.json', status='frozen', frozen='C2')
        kept = {p: p.read_bytes() for p in self.paths.out.rglob('*') if p.is_file()}
        for private in (PRIVATE, PRIVATE_2, PRIVATE_3):
            with self.subTest(private):
                arms, net = d132.build_arms(), Net()
                arms['C2'] = copy.deepcopy(arms['C'])
                arms['C2']['roles'][0]['definition'] += ' ' + private
                with mock.patch.object(d132, '_arms_for', return_value=(arms, 'C')), self.assertRaises(exp.Refused):
                    self.command('use-one', '--allow-cloud', net=net)
                self.assertEqual(net.sent, [])
                self.assertEqual({p: p.read_bytes() for p in self.paths.out.rglob('*') if p.is_file()}, kept)

    def test_the_guard_reads_every_section_of_the_private_documents_or_stops(self):
        rows = [r for its in exp.private_rows(self.paths).values() for r in its]
        got = exp.private_sections(self.paths, rows)
        self.assertEqual(len(got), 4)  # three sections and the stored sentences of one document
        frame, folder = self.private_inputs
        net, held, text = Net(), frame.read_bytes(), (folder / 'secret-doc').read_text()
        for what, change in (('no sentences', lambda: frame.write_bytes(b'')),
                             ('no document', lambda: (folder / 'secret-doc').unlink()),
                             ('another document', lambda: (folder / 'secret-doc').write_text('# A\n\nOther words.\n')
                              and frame.write_bytes(d132.row_bytes([dict(doc_id='secret-doc', text='Other words.')])))):
            with self.subTest(what):
                change()
                with mock.patch.object(exp, 'verify_freeze'), self.assertRaises(SystemExit):
                    self.paths.out.mkdir(exist_ok=True)
                    (self.paths.out / 'plan.json').write_text('{}')
                    exp.build_gate(self.paths, d132.build_arms())
                frame.write_bytes(held)
                (folder / 'secret-doc').write_text(text)
        self.assertEqual(net.sent, [])

    def test_the_private_documents_are_opened_by_mv127s_own_checked_functions(self):
        source = inspect.getsource(exp).split('def _private_inputs')[1].split('def private_sections')[0]
        self.assertIn("mz._stage_setup(paths.moves.parent, paths.moves / 'zones2-r313', None, mz.GATE_2)", source)
        self.assertIn("'zones2-r313', None, mz.GATE_2)", inspect.getsource(d132.freeze))
        self.assertIn('experiments/moves_zones.py', json.loads(d132.DEFAULT_RECORD.read_text())['code_sha256'])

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
        self.read_uses(net)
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
        for name in ('admission', 'use-one', 'use-two'):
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
        for bad, kept in ((TimeoutError(), True), (http_error(500), True), (http_error(402), False),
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

    def test_the_stop_of_a_judge_and_phase_and_of_the_row_and_no_project_ceiling(self):
        net = Net()
        with self.assertRaises(exp.OutOfMoney):
            self.ask(net, cloud=self.cloud({('admission', 'deepseek'): 0.001}))
        with mock.patch.object(exp, 'ROW_USD', 0.001), self.assertRaises(exp.OutOfMoney):
            self.ask(net)
        self.assertEqual(net.sent, [])
        a = exp.Ledger(self.paths.out / 'ledger.jsonl', {})
        a.reserve(60.0, 'one', 'deepseek')  # with the 6.26 USD before it above the 48 USD of D-117: this row counts apart
        self.assertEqual(a.spent, 60.0)

    def test_waiting_on_429_is_free_and_ends_nobody(self):
        for wait, want in ((None, [10, 20, 30, 40, 50, 60, 60]), ('45', [45, 45, 45, 45, 50, 60, 60]), ('90000', [900] * 7)):
            with self.subTest(wait):
                (self.paths.out / 'ledger.jsonl').unlink(missing_ok=True)
                exp.time.sleep.reset_mock()
                screen = io.StringIO()
                with contextlib.redirect_stderr(screen):
                    got = self.ask(Net(fail=lambda j, p, k: http_error(429, 'rate_limit_reached_error', wait) if k <= 100 else None),
                                   'kimi')
                self.assertIsNotNone(got['text'])
                slept = [c.args[0] for c in exp.time.sleep.call_args_list]
                self.assertEqual((len(slept), slept[:7]), (100, want))
                self.assertLess(self.ledger.spent, exp.worst_usd('kimi', got['prompt_bytes']))
                self.assertEqual(exp.money(self.paths)['tokens']['kimi']['http_429'], 100)
                self.assertEqual(screen.getvalue(), 'kimi: still waiting on http 429 (60 tries)\n')

    def test_an_empty_balance_is_a_stop_not_a_limit(self):
        net = Net(fail=lambda *a: http_error(429, 'exceeded_current_quota_error'))
        with self.assertRaisesRegex(exp.Stopped, 'provider: no balance'):
            self.ask(net, 'kimi')
        self.assertEqual((len(net.sent), self.ledger.spent), (1, 0.0))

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
            a.reserve(49.5, 'one', judge)
        with self.assertRaises(exp.OutOfMoney):
            a.reserve(1.51, 'two', 'minimax')


# --- the end -------------------------------------------------------------------------------------------------------

GOOD = dict(trial_parsed=16, trial_calls=16, rule_share=0.9, repeat_share=0.9)


class Outcome(unittest.TestCase):
    def end(self, *facts, lost=()):
        return exp.outcome(dict(zip(exp.JUDGES, facts)), lost)

    def test_none_one_two_three(self):
        bad = {**GOOD, 'repeat_share': 0.87}
        for facts, end in (((bad, bad, bad), 'no usable panel'), ((GOOD, bad, bad), 'one judge, reported alone'),
                           ((bad, bad, GOOD), 'one judge, reported alone'), ((GOOD, bad, GOOD), 'a panel of two'),
                           ((bad, GOOD, GOOD), 'a panel of two'), ((GOOD, GOOD, GOOD), 'a panel of three')):
            got = self.end(*facts)
            self.assertEqual(got['end'], end)
            self.assertEqual(got['judges'], [j for j, f in zip(exp.JUDGES, facts) if f is GOOD])
        self.assertEqual(exp.ENDS, ('no usable panel', 'one judge, reported alone', 'a panel of two', 'a panel of three'))

    def test_each_check_alone_fails_a_judge(self):
        for key, value, name in (('trial_parsed', 14, 'trial'), ('rule_share', 71 / 84, 'rule check'),
                                 ('repeat_share', 52 / 60, 'repeat check')):
            got = self.end({**GOOD, key: value}, GOOD, GOOD)
            self.assertEqual((got['end'], got['failed']), ('a panel of two', {'deepseek': [name]}))
        for key, value in (('trial_parsed', 15), ('rule_share', 72 / 84), ('repeat_share', 53 / 60)):
            self.assertEqual(self.end({**GOOD, key: value}, GOOD, GOOD)['end'], 'a panel of three')

    def test_a_figure_that_cannot_be_computed_fails_the_judge(self):
        for key in GOOD:
            for value in (None, float('nan'), float('inf'), 'x', True):
                got = self.end({**GOOD, key: value}, GOOD, {})
                self.assertEqual(got['judges'], ['minimax'], (key, value))
        self.assertEqual(self.end({}, {})['end'], 'no usable panel')
        self.assertEqual(exp.outcome({})['end'], 'no usable panel')
        self.assertEqual(self.end({**GOOD, 'trial_parsed': 15, 'trial_calls': 15}, GOOD)['end'],
                         'one judge, reported alone')

    def test_a_judge_lost_after_admission_no_longer_counts(self):
        got = self.end(GOOD, GOOD, GOOD, lost=['minimax'])
        self.assertEqual((got['end'], got['lost']), ('a panel of two', ['minimax']))
        self.assertEqual(self.end(GOOD, GOOD, GOOD, lost=list(exp.JUDGES))['end'], 'no usable panel')

    def test_a_judge_whose_run_was_stopped_is_lost_and_not_called_failed(self):
        got = self.end(GOOD, {}, {**GOOD, 'rule_share': 0.5}, lost=['minimax'])
        self.assertEqual((got['judges'], got['lost'], got['failed']), (['deepseek'], ['minimax'], {'kimi': ['rule check']}))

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
        (self.mv127 / 'run').mkdir()
        (self.mv127 / 'run' / 'round2-gemma.jsonl').write_text('')
        with self.assertRaises(SystemExit):  # it is being read: nobody can open the uses by calling it not approved
            exp.mv127_end(self.mv127, 'round-2-not-approved')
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

    def test_the_wording_of_use_two_comes_from_the_final_score_of_round_1(self):
        with self.assertRaises(SystemExit):
            exp.round_1_end(self.mv127)
        self.decide('invalid-round-1.json', status='repair_round_1', frozen=None, repair=['qwen'])
        with self.assertRaises(SystemExit):
            exp.round_1_end(self.mv127)
        self.decide('invalid-round-1-after-repair.json', status='not_measured', frozen='M')
        self.assertEqual(exp.round_1_end(self.mv127), dict(wording='M', status='not_measured'))
        self.decide('results-round-1.json', status='frozen', frozen='P')
        self.assertEqual(exp.round_1_end(self.mv127), dict(wording='P', status='frozen'))
        self.decide('results-round-1.json', status='round_2', frozen=None, best='C')
        self.assertEqual(exp.round_1_end(self.mv127), dict(wording='C', status='round_2'))  # round 2 need not have ended
        self.assertEqual(exp.round_1_end(self.mv127, 'round-1-not-measured'), dict(wording='M', status='round-1-not-measured'))

    def test_a_ruling_after_the_first_request_is_refused_not_ignored(self):
        self.freeze()
        self.admit()
        self.local_round()
        self.decide('results-round-1.json', status='frozen', frozen='C')
        self.command('use-one', '--allow-cloud')
        ruled = ('use-two', '--allow-cloud', '--ruling', 'round-1-not-measured')
        self.command(*ruled)
        held = (self.paths.out / 'use-two.json').read_bytes()
        self.assertEqual(json.loads(held)['wording'], 'M')
        self.command('use-two', '--allow-cloud')  # goes on as begun
        self.command(*ruled)
        self.assertEqual((self.paths.out / 'use-two.json').read_bytes(), held)
        self.command('score-uses')  # the ruling it began with holds here too
        self.assertEqual(self.results()['mv127']['status'], 'round-1-not-measured')
        (self.paths.out / 'results.json').unlink()
        (self.paths.out / 'use-two.json').unlink()
        self.command('use-two', '--allow-cloud')
        for late in (ruled, ('score-uses', '--ruling', 'round-1-not-measured')):
            with self.assertRaisesRegex(SystemExit, 'came later'):
                self.command(*late)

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
        self.read_uses()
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

    def test_the_budget_cuts_nothing_and_names_its_stops(self):
        self.freeze()
        its = json.loads(self.paths.record.read_text())['budget']
        self.assertEqual((its['row_stop_usd'], its['stop_times_the_estimate']), (150.0, 3.0))
        for phase, requests in (('admission', 16 + 84 * 3 + self.REPEAT * 6), ('use_one', 9 * self.ONE), ('use_one_c2', 3 * self.ONE),
                                ('use_two', 6 * self.PAIRS)):
            self.assertEqual(list(its[phase]), list(exp.JUDGES))
            for x in its[phase].values():
                self.assertEqual(x['requests'], requests)
                self.assertAlmostEqual(x['cap_usd'], 3 * x['estimate_usd'], places=3)
        self.assertNotIn('ceiling', json.dumps(its))
        self.assertIn('runaway stop', its['rule'])

    def test_the_record_names_the_guards_files_the_limits_left_and_what_binds_the_next_steps(self):
        self.freeze()
        held = json.loads(self.paths.record.read_text())
        self.assertIn('D-145, D-146', held['decision'])
        guard = held['private_text_guard']
        self.assertEqual(guard['private_rows'], {'round-1.jsonl': 1, 'round-2.jsonl': 1})
        self.assertEqual((guard['documents'], guard['sections']), (1, 3))
        self.assertEqual(guard['sha256'], json.loads(self.paths.d132_record.read_text())['sha256'])
        self.assertEqual(len(held['limits_left_by_d145']), 3)
        self.assertEqual(set(held['binds']), {'step_2a', 'step_2b', 'local'})
        tracked = json.loads(exp.Paths().record.read_text())
        self.assertEqual(tracked['private_text_guard']['private_rows'], {'round-1.jsonl': 24, 'round-2.jsonl': 26})
        self.assertEqual(tracked['private_text_guard']['documents'], 3)
        self.assertGreater(tracked['private_text_guard']['sections'], 1000)

    def test_the_tracked_record_holds_three_judges_all_sentences_and_the_estimate(self):
        held = json.loads(exp.Paths().record.read_text())
        self.assertEqual((list(held['judges']), held['ends']), (list(exp.JUDGES), list(exp.ENDS)))
        self.assertNotIn('left_out', held)
        its = held['budget']
        self.assertEqual({x['requests'] for x in its['use_one'].values()}, {200 * 3 * 3})
        self.assertEqual({x['requests'] for x in its['use_two'].values()}, {80 * 3})
        self.assertLess(its['row_estimate_usd'], 75)  # D-146: above this the lane is blocked
        self.assertAlmostEqual(its['row_estimate_usd'], sum(its['estimate_usd_by_judge'].values()), places=1)

    def test_the_commands_name_their_condition_its_check_and_a_lease(self):
        its = exp.step2_commands()
        self.assertEqual([x['step'] for x in its][:2], ['2a', '2a'])
        for x in its:
            self.assertTrue(x['condition'] and x['check'])
            self.assertIn('gq run -c ', x['command'])
            self.assertIn('embed-write MV-132', x['command'])
            if 'unload' not in x['command']:
                self.assertIn('OPENBLAS_NUM_THREADS=', x['command'])
        self.assertEqual([re.search(r'judges (\S+) --allow', x['command'])[1] for x in its if '--allow-cloud' in x['command']],
                         ['admission', 'use-one', 'use-two', 'use-one'])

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

    def score(self, n=100, judge=None, local=None, wordings='PMC', chosen='M'):
        """``judge`` / ``local``: {(name, wording): sentences without a role}; a judge is unclear there, a reader silent."""
        places = [[f'd{i % 10}', 's', i] for i in range(n)]
        blocks = [[j for w in wordings for j in exp._jobs('one', [p], w, range(3))] for p in places]
        done = {j: {x['job_key']: dict(label=x['read'] + 1 if x['place'][2] in (judge or {}).get((j, x['wording']), ())
                                       else x['place'][2] % 8 + 1) for b in blocks for x in b} for j in exp.JUDGES}
        held = {w: {who: {tuple(p): -1 if p[2] in (local or {}).get((who, w), ()) else p[2] % 8 + 1 for p in places}
                    for who in d132.READERS} for w in 'PMC'}
        with mock.patch.object(exp, 'DRAWS', 20):
            return exp.score_one({p[0]: 'arxiv' for p in places}, blocks, done, tuple(wordings), chosen, held)

    def figures(self, got):
        """The figures that are not measured, as "raters wording" or "raters P-wording"."""
        out = set()
        for name, group in dict(got['pairs'], each_other=got['judges_with_each_other'],
                                beside=got['judges_with_local_readers']).items():
            for x, label in [(x, w) for w, x in group['alone'].items()] + [(x, f'P-{w}') for w, x in group['against_P'].items()]:
                self.assertEqual('kappa' in x, x['measured'])  # the counts always, the figure only if it is measured
                self.assertTrue(x['measured'] or x['why'].startswith('not measured'))
                if 'sentences' in x:
                    self.assertEqual(x['sentences'] + x['without_a_role'], got['sentences'])
                if not x['measured']:
                    out.add(f'{name} {label}')
        return out

    OF_KIMI = ('deepseek+kimi', 'minimax+kimi', 'kimi+gemma', 'kimi+qwen', 'each_other', 'beside')

    def test_every_wording_alone_and_each_other_one_against_p_with_mv127s_marked(self):
        got = self.score(chosen='C')
        self.assertEqual((got['wordings'], got['mv127_chose']), (['P', 'M', 'C'], 'C'))
        for group in (got['judges_with_each_other'], got['judges_with_local_readers'], *got['pairs'].values()):
            self.assertEqual((list(group['alone']), list(group['against_P'])), (['P', 'M', 'C'], ['M', 'C']))
            self.assertEqual({w: list(x['kappa']) for w, x in group['alone'].items()}, {w: [w] for w in 'PMC'})
            self.assertEqual({w: list(x['kappa']) for w, x in group['against_P'].items()}, {w: ['P', w] for w in 'MC'})
            self.assertEqual({x['difference'] for x in group['against_P'].values()}, {0.0})
        self.assertEqual(len(got['pairs']), 3 + 6 + 1)

    def test_the_bar_for_a_judge_just_below_at_and_above(self):
        for missing in (6, 5, 4):
            for wording in 'PMC':
                got = self.score(judge={('kimi', wording): range(missing)})
                hit = {wording, 'P-M', 'P-C'} if wording == 'P' else {wording, f'P-{wording}'}  # only what compares it
                self.assertEqual(self.figures(got), {f'{x} {w}' for x in self.OF_KIMI for w in hit} if missing == 6 else set())
                self.assertEqual(got['pairs']['deepseek+kimi']['alone'][wording]['answered'],
                                 dict(deepseek=100, kimi=100 - missing))
                self.assertTrue(got['measured'])  # the other judges' figures stand

    def test_the_bar_for_a_local_reader_just_below_at_and_above(self):
        raters = (*(f'{j}+gemma' for j in exp.JUDGES), 'gemma+qwen', 'beside')
        for missing in (6, 5, 4):
            got = self.score(local={('gemma', 'M'): range(missing)})
            self.assertEqual(self.figures(got), {f'{x} {w}' for x in raters for w in ('M', 'P-M')} if missing == 6 else set())

    def test_a_rater_needs_its_roles_under_both_wordings_that_are_compared(self):
        got = self.score(judge={('kimi', 'P'): range(3), ('kimi', 'M'): range(3, 6)})
        self.assertEqual(self.figures(got), {f'{x} P-M' for x in self.OF_KIMI})

    def test_the_floor_is_counted_on_the_sentences_with_a_role_from_every_rater(self):
        # 41 of 43 each is above 95 %, but only 39 sentences are common.
        got = self.score(43, judge={('deepseek', 'P'): (0, 1), ('minimax', 'P'): (2, 3)})
        self.assertEqual(self.figures(got), {f'{x} {w}' for x in ('deepseek+minimax', 'each_other', 'beside')
                                             for w in ('P', 'P-M', 'P-C')})
        self.assertEqual(got['judges_with_each_other']['alone']['P']['sentences'], 39)
        self.assertEqual(self.figures(self.score(42, judge={('minimax', 'P'): (2, 3)})), set())

    def test_an_amended_wording_has_no_figure_with_the_local_readers(self):
        got = self.score(wordings=['P', 'M', 'C', 'C2'], chosen='C2')
        with_local = [f'{j}+{who}' for j in exp.JUDGES for who in d132.READERS] + ['gemma+qwen', 'beside']
        self.assertEqual(self.figures(got), {f'{x} {w}' for x in with_local for w in ('C2', 'P-C2')})
        self.assertIn('never read this wording', got['pairs']['kimi+gemma']['alone']['C2']['why'])

    def test_the_bar_and_what_it_is_counted_on_stand_in_the_record(self):
        held = json.loads(exp.Paths().record.read_text())['uses']
        self.assertEqual((held['one_sentences_least'], held['one_roles_least_percent']), (40, 95))
        for said in ('every rater', 'unclear', 'under each wording it compares', 'not measured'):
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
    def test_a_panel_of_three_to_the_end(self):
        self.freeze()
        net = Net()
        got = self.admit(net)
        self.assertEqual((got['end'], got['judges']), ('a panel of three', list(exp.JUDGES)))
        self.assertEqual(len(net.sent), 3 * (16 + 84 * 3 + self.REPEAT * 6))
        self.assertTrue(all('How to label:' in p for p in net.prompts()))  # admission uses wording C
        net = Net()
        self.command('use-one', '--allow-cloud', net=net)  # MV-127 has not even begun
        self.assertEqual(len(net.sent), 3 * 3 * 3 * self.ONE)
        self.local_round()
        net = Net()
        self.command('use-two', '--allow-cloud', net=net)
        self.assertEqual(len(net.sent), 3 * 3 * self.PAIRS * 2)
        self.command('score-uses')
        res = self.results()
        self.assertEqual(res['end'], 'a panel of three')
        one = res['use_one']
        self.assertEqual((one['sentences'], one['below_200'], one['mv127_chose']), (self.ONE, True, 'M'))
        self.assertEqual(sorted(one['pairs']), sorted([
            'deepseek+minimax', 'deepseek+kimi', 'minimax+kimi', 'gemma+qwen',
            *(f'{j}+{r}' for j in exp.JUDGES for r in d132.READERS)]))
        self.assertEqual(one['pairs']['deepseek+kimi']['alone']['C']['kappa']['C']['point'], 1.0)
        self.assertEqual(one['judges_with_each_other']['against_P']['M']['difference'], 0.0)
        self.assertEqual(res['use_two']['wording'], 'M')
        for j in exp.JUDGES:
            two = res['use_two']['judges'][j]
            self.assertEqual(sum(two['disputed'].values()), self.PAIRS)
            self.assertEqual(sum(two['agreed'].values()), self.PAIRS)
        self.assertGreater(res['money']['spent_usd'], 0)
        self.assertEqual(set(res['tokens']), set(exp.JUDGES))
        self.assertGreater(res['tokens']['kimi']['prompt_tokens'], 0)
        for limit in ('not the truth', 'private text', 'steadiness'):
            self.assertIn(limit, ' '.join(res['limits']))

    # --- D-146: unread until MV-127's wording is final ---------------------------------------------------------------

    def keys(self, x):
        for k, v in x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ():
            yield k
            yield from self.keys(v)

    def stored(self):
        return {str(p.relative_to(self.paths.out)) for p in self.paths.out.rglob('*') if p.is_file()}

    def test_the_uses_show_only_requests_errors_tokens_and_usd(self):
        self.freeze()
        self.admit()
        before = self.stored()
        # the same counts whatever the judges say: 'unclear' everywhere, one role everywhere, steady roles
        shown = []
        self.local_round(frozen=None, status='round_2', best='C')
        for answer in (None, lambda judge, prompt, k: f'1: {ROLES[0]}', lambda judge, prompt, k: f'1: {ROLES[k % 8]}'):
            for p in [*(self.paths.out / 'run').glob('one-*'), *(self.paths.out / 'run').glob('two-*'), self.paths.out / 'ledger.jsonl',
                      self.paths.out / 'use-two.json']:
                p.unlink(missing_ok=True)
            shown.append(self.read_uses(Net(answer)))
        self.assertEqual(shown[0], shown[1])
        self.assertEqual(shown[0], shown[2])
        for got in shown[0]:
            self.assertEqual(set(got), {'phase', 'stopped', 'errors', 'money', 'tokens'})
            self.assertEqual(set(self.keys(got['tokens'])) - set(exp.JUDGES), {
                'requests', 'http_429', 'prompt_tokens', 'cached_tokens', 'completion_tokens', 'usd'})
            self.assertEqual(got['errors'], {j: {} for j in exp.JUDGES})
        new = {f'run/{p}-{j}.jsonl' for p in ('one', 'two') for j in exp.JUDGES} | {'use-two.json'}
        self.assertEqual(self.stored() - before, new)  # the judges' own journals and the picked places; no figure
        self.assertEqual(set(json.loads((self.paths.out / 'use-two.json').read_text())), {'wording', 'status', 'pairs'})

    def test_score_uses_refuses_and_shows_nothing_until_the_wording_is_final(self):
        self.freeze()
        self.admit()
        self.command('use-one', '--allow-cloud')

        def refused(*more):
            before, screen = self.stored(), io.StringIO()
            with mock.patch.object(exp, '_votes', side_effect=AssertionError('an answer was looked at')), \
                    mock.patch.object(exp, '_done', side_effect=AssertionError('a journal was opened')), \
                    contextlib.redirect_stdout(screen), self.assertRaisesRegex(SystemExit, 'has not ended|is being read'):
                exp.main(['score-uses', *more])
            self.assertEqual((screen.getvalue(), self.stored()), ('', before))
        for more in ((), ('--close',)):
            refused(*more)  # MV-127 has no score at all
        self.decide('invalid-round-1.json', status='repair_round_1', frozen=None, repair=['qwen'])
        refused('--close')
        self.local_round(frozen=None, status='round_2', best='C')
        self.command('use-two', '--allow-cloud')
        for more in ((), ('--close',), ('--ruling', 'round-2-not-measured')):
            refused(*more)  # round 2 is asked for
        (self.mv127 / 'run' / 'round2-qwen.jsonl').write_text('')
        refused('--ruling', 'round-2-not-approved')
        self.decide('invalid-round-2.json', status='repair_round_2', frozen=None, repair=['qwen'])
        refused('--close')
        self.decide('results-round-2.json', status='frozen', frozen='C')
        self.command('score-uses')
        self.assertEqual((self.results()['use_one']['mv127_chose'], self.results()['use_two']['wording']), ('C', 'C'))

    def test_use_two_waits_for_the_final_score_of_round_1(self):
        self.freeze()
        self.admit()
        net = Net()
        self.local_round(name='invalid-round-1.json', status='repair_round_1', frozen=None)
        with self.assertRaisesRegex(SystemExit, 'round 1 of MV-127 has not ended'):
            self.command('use-two', '--allow-cloud', net=net)
        self.assertEqual(net.sent, [])
        self.decide('invalid-round-1-after-repair.json', status='not_measured', frozen='M')
        self.command('use-two', '--allow-cloud', net=net)
        self.assertEqual(len(net.sent), 3 * 3 * self.PAIRS * 2)

    # --- D-146: each judge on its own --------------------------------------------------------------------------------

    def test_a_judge_limited_by_429_holds_up_nobody_and_keeps_its_trial(self):
        self.freeze()
        limited = Net(fail=lambda judge, prompt, k: http_error(429, 'rate_limit_reached_error') if judge == 'kimi' and k % 4 else None)
        got = self.admit(limited)
        self.assertEqual((got['end'], got['figures']['kimi']['trial_parsed']), ('a panel of three', 16))
        self.assertGreater(got['tokens']['kimi']['http_429'], 900)

        # Kimi waits until the two others have finished the whole of use one
        others, net = threading.Event(), Net()
        whole = 2 * 3 * 3 * self.ONE

        def fail(judge, prompt, k):
            if judge == 'kimi':
                self.assertTrue(others.wait(30), 'the others waited for Kimi')
                return http_error(429, 'rate_limit_reached_error') if k % 4 == 1 else None
            if len(net.prompts('deepseek')) + len(net.prompts('minimax')) >= whole:
                others.set()
        net.fail = fail
        one = self.command('use-one', '--allow-cloud', net=net)
        self.assertEqual(one['stopped'], {})
        self.local_round()
        self.command('use-two', '--allow-cloud')
        self.command('score-uses')
        self.assertEqual((self.results()['end'], self.results()['use_one']['sentences']), ('a panel of three', self.ONE))

    def test_one_command_holds_the_lock(self):
        self.ready()
        net = Net()
        with exp._alone(self.paths):
            for name in ('use-one', 'use-two'):
                with self.assertRaisesRegex(SystemExit, 'another run holds the lock'):
                    self.command(name, '--allow-cloud', net=net)
        self.assertEqual(net.sent, [])

    def capped(self, phase, judge, usd):
        held = json.loads(self.paths.record.read_text())
        held['budget'][phase][judge]['cap_usd'] = usd
        self.paths.record.write_text(json.dumps(held))
        return mock.patch.object(exp, 'verify_freeze', return_value={'ok': True})

    def test_a_runaway_stop_in_admission_is_a_stopped_run_and_not_a_failed_judge(self):
        self.freeze()
        with self.capped('admission', 'minimax', 0.2):
            got = self.command('admission', '--allow-cloud')
            self.assertEqual(got['stopped'], {'minimax': 'runaway stop'})
            again = Net()
            self.command('admission', '--allow-cloud', net=again)
            self.assertEqual(again.sent, [])  # it stays stopped
            with self.assertRaisesRegex(SystemExit, 'minimax is not finished .runaway stop.'):
                self.command('score-admission')
            got = self.command('score-admission', '--close')
        self.assertEqual((got['end'], got['judges'], got['lost']), ('a panel of two', ['deepseek', 'kimi'], ['minimax']))
        self.assertEqual((got['stops'], got['failed']), ({'minimax': 'runaway stop'}, {}))

    def test_a_runaway_stop_in_use_one_stops_one_judge_and_the_others_read_everything(self):
        self.ready()
        with self.capped('use_one', 'deepseek', 0.2):
            got = self.command('use-one', '--allow-cloud')
            self.assertEqual(got['stopped'], {'deepseek': 'runaway stop'})
            self.command('use-two', '--allow-cloud')
            with self.assertRaisesRegex(SystemExit, 'not finished: use one of deepseek'):
                self.command('score-uses')
            self.command('score-uses', '--close')
        res = self.results()
        self.assertEqual((res['end'], res['lost'], res['failed']), ('a panel of two', ['deepseek'], {}))
        self.assertEqual((res['use_one']['sentences'], res['use_two']['pairs']), (self.ONE, self.PAIRS))

    def test_the_stop_of_the_row_stops_everyone(self):
        self.ready()
        with mock.patch.object(exp, 'ROW_USD', exp.Ledger(self.paths.out / 'ledger.jsonl', {}).spent + 0.5), \
                mock.patch.object(exp, 'verify_freeze'):
            got = self.command('use-one', '--allow-cloud')
        self.assertEqual(got['stopped'], dict.fromkeys(exp.JUDGES, 'runaway stop'))

    def test_a_judge_that_is_only_behind_can_be_given_up_without_cutting_the_others(self):
        self.ready()

        class Kill(BaseException):
            pass
        net = Net()
        net.fail = lambda judge, *a: (_ for _ in ()).throw(Kill()) if judge == 'kimi' and len(net.prompts('kimi')) > 80 else None
        with self.assertRaises(Kill):  # the lease ended while Kimi was still reading
            self.command('use-one', '--allow-cloud', net=net)
        self.command('use-two', '--allow-cloud')
        with self.assertRaisesRegex(SystemExit, 'not finished: use one of kimi'):
            self.command('score-uses')
        self.command('score-uses', '--close')
        res = self.results()
        self.assertEqual((res['end'], res['lost'], res['use_one']['sentences']), ('a panel of two', ['kimi'], self.ONE))

    def test_one_judge_is_reported_alone_and_never_called_a_panel(self):
        self.freeze()
        wobbly = Net(lambda judge, prompt, k: right(prompt) if judge == 'minimax' or target(prompt) in RIGHT
                     else f'1: {ROLES[k % 8]}')
        got = self.admit(wobbly)
        self.assertEqual((got['end'], got['judges']), ('one judge, reported alone', ['minimax']))
        self.assertNotIn('panel', json.dumps(got).lower())
        self.local_round()
        net = Net()
        self.read_uses(net)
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
        self.assertEqual(len(net.sent), 48)  # a judge that fails a check is asked nothing more
        self.assertEqual(got['figures']['minimax']['trial_parsed'], 0)
        self.local_round()
        for name in ('use-one', 'use-two'):
            with self.assertRaises(SystemExit):
                self.command(name, '--allow-cloud')
        with self.assertRaisesRegex(SystemExit, 'nothing to score'):
            self.command('score-uses')

    def test_the_rule_check_fails_a_judge_and_its_repeat_is_not_asked(self):
        self.freeze()
        net = Net(lambda judge, prompt, k: f'1: {ROLES[0]}' if judge == 'minimax' else right(prompt))
        got = self.admit(net)
        self.assertEqual((got['end'], got['failed']), ('a panel of two', {'minimax': ['rule check', 'repeat check']}))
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
        done = 3 * (16 + 84 * 3 + self.REPEAT * 6)
        self.assertTrue(done <= len(second.sent) + 450 <= done + 3)
        self.command('admission', '--allow-cloud', net=third)
        self.assertEqual(third.sent, [])
        self.assertEqual(self.command('score-admission')['end'], 'a panel of three')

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
        self.assertEqual(got['end'], 'a panel of three')
        self.assertEqual(len(only_rule.sent), 3 * (16 + 84 * 4 + self.REPEAT * 6))

    def tearDownFiles(self):
        for p in sorted(self.paths.out.rglob('*'), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()

    def test_a_judge_the_provider_refuses_stops_and_can_be_closed(self):
        self.freeze()
        net = Net(fail=lambda judge, prompt, k: http_error(404) if judge == 'minimax' else None)
        self.command('admission', '--allow-cloud', net=net)
        self.assertEqual(len(net.prompts('minimax')), 1)
        with self.assertRaises(SystemExit):
            self.command('score-admission')
        got = self.command('score-admission', '--close')
        self.assertEqual((got['end'], got['stops']), ('a panel of two', {'minimax': 'provider: http 404'}))
        self.assertEqual((got['lost'], got['failed']), (['minimax'], {}))
        with self.assertRaises(SystemExit):  # a closed admission is not opened again
            self.command('admission', '--allow-cloud')

    def test_a_judge_lost_in_use_one_is_left_out_everywhere(self):
        self.ready()
        got = self.command('use-one', '--allow-cloud', net=self.gone('minimax'))
        self.assertEqual(got['stopped'], {'minimax': 'provider: http 404'})
        with self.assertRaises(SystemExit):
            self.command('score-uses')
        with self.assertRaises(SystemExit):  # only a judge that stopped can be given up
            self.command('use-one', '--allow-cloud', '--lost', 'deepseek')
        net = Net()
        self.command('use-two', '--allow-cloud', '--lost', 'minimax', net=net)
        self.assertNotIn('minimax', {j for j, _, _ in net.sent})
        self.command('score-uses')
        res = self.results()
        self.assertEqual((res['end'], res['lost']), ('a panel of two', ['minimax']))
        self.assertEqual(res['use_one']['sentences'], self.ONE)
        self.assertNotIn('minimax', json.dumps([res['use_one'], res['use_two']]))

    # --- D-145: the minor points -------------------------------------------------------------------------------------

    def ready(self, **decision):
        self.freeze()
        self.admit()
        self.local_round(**decision)

    def gone(self, *judges, after=20):
        """Every judge answers ``after`` requests; then the provider of each of ``judges`` refuses for good."""
        calls = Counter()

        def fail(judge, prompt, k):
            calls[judge] += 1
            return http_error(404) if judge in judges and calls[judge] > after else None
        return Net(fail=fail)

    def stops(self):
        return self.paths.out / 'run' / 'stops.jsonl'

    def test_three_answered_sentences_give_no_agreement(self):
        self.ready()  # the auditor's case of D-145: nearly every sentence stays without a role
        rows = exp.Public(self.paths.public).sections
        order = json.loads((self.paths.out / 'plan.json').read_text())['order'][:self.ONE]
        silent = {d132._frames(rows[d, s])[i] for d, s, i in order[3:]}
        self.read_uses(Net(lambda judge, prompt, k: f'1: {ROLES[k % 3]}' if target(prompt) in silent else right(prompt)))  # unclear
        self.command('score-uses')
        one = self.results()['use_one']
        self.assertEqual((one['sentences'], one['measured']), (self.ONE, False))
        both = one['judges_with_each_other']['alone']['P']
        self.assertEqual((both['measured'], both['sentences'], both['answered']), (False, 3, dict.fromkeys(exp.JUDGES, 3)))
        self.assertNotIn('kappa', json.dumps([one['judges_with_each_other'], one['judges_with_local_readers']]))

    def test_a_cut_last_line_of_the_stops_is_dropped_and_said(self):
        self.ready()
        self.command('use-one', '--allow-cloud', net=self.gone('minimax'))

        def tear():
            with self.stops().open('a') as f:
                f.write('{"phase": "one", "judge": "mini')
        tear()
        with self.assertWarnsRegex(UserWarning, 'stops.jsonl'), self.assertRaisesRegex(SystemExit, 'not finished'):
            self.command('score-uses')
        with self.assertWarnsRegex(UserWarning, 'stops.jsonl'):
            self.command('use-two', '--allow-cloud', '--lost', 'minimax')
        self.assertTrue(all(json.loads(x) for x in self.stops().read_text().splitlines()))  # nothing was glued to it
        tear()
        with self.assertWarnsRegex(UserWarning, 'stops.jsonl'):
            self.command('use-two', '--allow-cloud')
        tear()
        with self.assertWarnsRegex(UserWarning, 'stops.jsonl'):
            self.command('score-uses')
        self.assertEqual((self.results()['end'], self.results()['lost']), ('a panel of two', ['minimax']))

    def test_judges_that_stopped_do_not_count_after_close(self):
        self.ready()
        self.command('use-one', '--allow-cloud', net=self.gone('minimax', 'kimi', after=70))
        self.command('score-uses', '--close')
        res = self.results()
        self.assertEqual((res['end'], res['judges'], res['lost']), ('one judge, reported alone', ['deepseek'], ['kimi', 'minimax']))
        self.assertNotIn('panel', json.dumps(res).lower())
        self.assertNotIn('minimax', json.dumps([res['use_one'], res['use_two']]))
        self.assertEqual(res['use_one']['sentences'], self.ONE)
        self.assertEqual(res['use_two'], dict(measured=False, why='use two was never begun', stopped_by='given up'))

    def test_close_after_a_kill_keeps_every_judge(self):
        self.ready()

        class Kill(BaseException):
            pass
        net = Net()
        net.fail = lambda *a: (_ for _ in ()).throw(Kill()) if len(net.sent) > 300 else None
        with self.assertRaises(Kill):
            self.command('use-one', '--allow-cloud', net=net)
        self.command('score-uses', '--close')  # nobody stopped and nobody has finished: an even, smaller sample of all
        res = self.results()
        self.assertEqual((res['end'], res['lost'], res['use_one']['stopped_by']), ('a panel of three', [], 'given up'))
        self.assertTrue(0 < res['use_one']['sentences'] < self.ONE)

    def test_every_judge_lost_still_writes_a_result_with_the_money(self):
        for way in ('close', 'lost'):
            with self.subTest(way):
                self.tearDownFiles()
                self.ready()
                self.command('use-one', '--allow-cloud', net=self.gone(*exp.JUDGES))
                if way == 'close':
                    self.command('score-uses', '--close')
                else:
                    for judge in ('minimax', 'kimi'):
                        self.command('use-one', '--allow-cloud', '--lost', judge, net=self.gone(*exp.JUDGES, after=0))
                    net = Net()
                    with self.assertRaisesRegex(SystemExit, 'score-uses'):
                        self.command('use-one', '--allow-cloud', '--lost', 'deepseek', net=net)
                    self.assertEqual(net.sent, [])
                    self.command('score-uses')
                res = self.results()
                self.assertEqual((res['end'], res['judges'], res['lost']), ('no usable panel', [], sorted(exp.JUDGES)))
                self.assertEqual((res['use_one']['measured'], res['use_two']['measured']), (False, False))
                self.assertGreater(res['money']['by_phase']['one'], 0)
                self.assertEqual(res['money']['spent_usd'], round(
                    exp.Ledger(self.paths.out / 'ledger.jsonl', {}).spent, 6))

    def test_lost_is_refused_for_a_judge_that_came_back(self):
        self.ready()
        self.command('use-one', '--allow-cloud', net=self.gone('minimax'))

        class Kill(BaseException):
            pass
        net = Net()
        net.fail = lambda *a: (_ for _ in ()).throw(Kill()) if len(net.sent) > 30 else None
        with self.assertRaises(Kill):  # its last run was cut, it did not end in a stop
            self.command('use-one', '--allow-cloud', net=net)
        with self.assertRaisesRegex(SystemExit, 'minimax'):
            self.command('use-one', '--allow-cloud', '--lost', 'minimax')
        self.read_uses()  # it finishes
        with self.assertRaisesRegex(SystemExit, 'minimax'):
            self.command('use-two', '--allow-cloud', '--lost', 'minimax')
        self.command('score-uses')
        self.assertEqual((self.results()['end'], self.results()['lost']), ('a panel of three', []))

    def test_lost_waits_for_a_run_that_is_still_going(self):
        self.ready()
        self.command('use-one', '--allow-cloud', net=self.gone('minimax'))
        before = self.stops().read_bytes()
        with exp._alone(self.paths), self.assertRaises(SystemExit):
            self.command('use-one', '--allow-cloud', '--lost', 'minimax')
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
        self.assertEqual(got['end'], 'a panel of three')

    def test_one_refused_sentence_is_unanswered_and_does_not_stop_the_judge(self):
        self.freeze()
        one = next(iter(RIGHT))
        net = Net(fail=lambda judge, prompt, k: http_error(400) if target(prompt) == one else None)
        got = self.admit(net)
        self.assertEqual(got['end'], 'a panel of three')
        self.assertEqual(got['figures']['minimax']['rule_right'], 83)
        self.assertEqual(sum(target(p) == one for p in net.prompts('minimax')), 3)  # one attempt a read

    def test_the_uses_wait_for_a_closed_admission(self):
        self.freeze()
        self.local_round()
        self.command('admission', '--allow-cloud')
        net = Net()
        for name in ('use-one', 'use-two'):
            with self.assertRaisesRegex(SystemExit, 'the admission is not closed'):
                self.command(name, '--allow-cloud', net=net)
        self.assertEqual(net.sent, [])

    def test_use_one_stands_also_if_the_present_wording_is_chosen(self):
        self.ready(frozen='P')
        self.read_uses()
        self.command('score-uses')
        res = self.results()
        self.assertEqual((res['use_one']['mv127_chose'], res['use_one']['measured'], res['use_two']['wording']), ('P', True, 'P'))

    def test_an_amended_wording_is_read_afterwards_by_the_same_command(self):
        self.ready(frozen=None, status='round_2', best='C')
        self.read_uses()
        self.decide('results-round-2.json', status='frozen', frozen='C2')
        arms = d132.build_arms()
        arms['C2'] = copy.deepcopy(arms['C'])
        arms['C2']['roles'][0]['definition'] += ' Invented addition.'
        net = Net()
        with self.assertRaisesRegex(SystemExit, 'not finished: use one of deepseek'):  # C2 is still unread
            self.command('score-uses')
        with mock.patch.object(d132, '_arms_for', return_value=(arms, 'C')):
            self.command('use-one', '--allow-cloud', net=net)
            self.assertEqual(len(net.sent), 3 * 3 * self.ONE)
            self.command('use-one', '--allow-cloud', net=net)
            self.assertEqual(len(net.sent), 3 * 3 * self.ONE)  # nothing is open
        self.assertTrue(all('Invented addition.' in p and 'two functions' not in p for p in net.prompts()))
        order = json.loads((self.paths.out / 'plan.json').read_text())['order'][:self.ONE]
        rows = exp.Public(self.paths.public).sections
        self.assertEqual({target(p) for p in net.prompts()}, {d132._frames(rows[d, s])[i] for d, s, i in order})
        self.command('score-uses')
        res = self.results()
        self.assertEqual(res['mv127'], dict(chosen='C2', read_on_round_1='C', status='frozen'))
        self.assertEqual(res['use_two']['wording'], 'C')
        pairs = res['use_one']['pairs']
        self.assertTrue(pairs['deepseek+kimi']['against_P']['C2']['measured'])
        self.assertFalse(pairs['minimax+gemma']['alone']['C2']['measured'])
        self.assertTrue(pairs['minimax+gemma']['alone']['C']['measured'])

    def test_an_amended_wording_that_was_given_up_cuts_nothing_off(self):
        self.ready(frozen=None, status='round_2', best='C')
        self.read_uses()
        self.decide('results-round-2.json', status='frozen', frozen='C2')
        self.command('score-uses', '--close')
        one = self.results()['use_one']
        self.assertEqual((one['wordings'], one['sentences'], one['mv127_chose']), (['P', 'M', 'C'], self.ONE, 'C2'))
        self.assertEqual((self.results()['end'], one['stopped_by']), ('a panel of three', 'given up'))

    def test_no_judge_sees_another_answer_or_the_group_of_a_sentence(self):
        self.freeze()
        net = Net()
        self.admit(net)
        self.local_round()
        self.read_uses(net)
        arms = d132.build_arms()
        heads = {exp.head_of(w, arms, t) for w in 'PMC' for t in (False, True)}
        for prompt in set(net.prompts()):
            head = next(h for h in heads if prompt.startswith(h))
            self.assertIsNone(exp.TELLS.search(head))
            self.assertNotIn('disputed', prompt)
        by = {j: sorted(net.prompts(j)) for j in exp.JUDGES}
        self.assertTrue(by['deepseek'] == by['minimax'] == by['kimi'])  # the same prompts for every judge
        self.assertTrue(all(len(b['messages']) == 1 for _, b, _ in net.sent))

    def test_the_result_says_nothing_about_which_wording_to_take(self):
        self.ready()
        self.read_uses()
        self.command('score-uses')
        self.assertFalse({'frozen', 'decision', 'best', 'winner', 'recommended'} & set(self.keys(self.results())))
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
