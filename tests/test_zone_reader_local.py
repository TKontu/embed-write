"""ZP-13: the local zone reader (row ZP-13 of docs/todo-09-corpus.md). Synthetic only: no corpus text, a fake
OpenAI-compatible endpoint on loopback; no call leaves the machine."""
from __future__ import annotations

import hashlib
import http.server
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from experiments import moves_zones as mz
from experiments import zone_probe as zp
from experiments import zone_reader_local as zrl

ZONES = ['zone-a', 'zone-b', 'zone-c', 'zone-d', 'zone-e', 'zone-f']
OTHER = 'other'
ALIAS = 'c0.test-alias'  # A201 (D-063 alias rule): was unprefixed 'test-alias', now refused
KEY = 'sk-test-SECRET-key-123'


class Fake(http.server.BaseHTTPRequestHandler):
    """Routes by path; every request is recorded on the server."""

    def log_message(self, *a):
        pass

    def _go(self, method):
        n = int(self.headers.get('Content-Length') or 0)
        body = self.rfile.read(n) if n else b''
        srv = self.server
        srv.requests.append({'method': method, 'path': self.path, 'headers': dict(self.headers),
                             'body': json.loads(body) if body else None})
        route = srv.routes.get((method, self.path.split('?')[0]))
        if route is None:
            self.send_response(404)
            self.end_headers()
            return
        status, payload, extra = route(srv, srv.requests[-1])
        if status == 'sleep':
            time.sleep(payload)
            status, payload, extra = 200, {'running': []}, {}
        data = json.dumps(payload).encode() if not isinstance(payload, bytes) else payload
        self.send_response(status)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client timed out first

    def do_GET(self):
        self._go('GET')

    def do_POST(self):
        self._go('POST')


def reply_for(srv, req, labels=None, finish='stop'):
    """A chat reply labelling every numbered paragraph of the prompt with the next scripted labels."""
    prompt = req['body']['messages'][0]['content']
    n = sum(1 for line in prompt.splitlines() if line[:1].isdigit() and '. ' in line[:4])
    labs = labels or [ZONES[i % len(ZONES)] for i in range(n)]
    text = '<think>hidden</think>' + '\n'.join(f'{i + 1}: {z}' for i, z in enumerate(labs[:n]))
    return 200, {'model': ALIAS, 'choices': [{'message': {'content': text}, 'finish_reason': finish}]}, {}


def running(alias=ALIAS, state='ready'):
    return lambda srv, req: (200, {'running': [{'model': alias, 'state': state}]}, {})


def models(*ids):
    return lambda srv, req: (200, {'object': 'list', 'data': [{'id': i} for i in ids]}, {})


class FakeServer:
    def __enter__(self):
        self.srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Fake)
        self.srv.requests, self.srv.routes = [], {}
        self.srv.handle_error = lambda *a: None  # the connection-error case raises on purpose
        self.t = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.t.start()
        self.port = self.srv.server_address[1]
        self.base = f'http://127.0.0.1:{self.port}/v1'
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()

    def route(self, method, path, fn):
        self.srv.routes[(method, path)] = fn

    def standard(self, chat=reply_for):
        self.route('GET', '/v1/models', models(ALIAS, 'someone-elses-model'))
        self.route('GET', '/running', running())
        self.route('POST', '/v1/chat/completions', chat)

    @property
    def chats(self):
        return [r for r in self.srv.requests if r['method'] == 'POST']


def synthetic_data():
    """Two sections, three windows, drawn counts 8, 3 and 2 (chunks of 6: four jobs). No corpus text."""
    views, wins = {}, []
    secs = [(('doc-b', 's1'), [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10]]), (('doc-a', 's2'), [[0, 1]])]
    for k, groups in secs:
        paras = []
        for g in groups:
            for p in g:
                paras.append({'text': f'Synthetic paragraph {p}.', 'frame': [f'Synthetic paragraph {p}.'], 'par': p})
        views[k] = {'heading': 'Synthetic heading', 'paragraphs': paras}
        for wi, g in enumerate(groups):
            wins.append((k, wi, {'pars': list(g), 'drawn': list(g)}))
    order = [(k, p) for k, wi, w in wins for p in w['drawn']]
    return {'wins': wins, 'views': views, 'zones': list(ZONES), 'rendered': '\n'.join(ZONES), 'order': order,
            'labels': {'minimax': {x: ZONES[0] for x in order}, 'deepseek': {x: ZONES[0] for x in order}},
            'area_of': {'doc-a': 'kind-1', 'doc-b': 'kind-2'}, 'inputs_sha256': {}}


class Setup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.out = self.d / 'out'
        self.rec = self.d / 'prereg'
        self.rec.mkdir()
        self.env = self.d / '.env'
        self.env.write_text(f'LOCAL_LLM_API_KEY={KEY}\n')
        self.data = synthetic_data()
        p = mock.patch.dict(os.environ, {}, clear=False)
        p.start()
        os.environ.pop('LOCAL_LLM_API_KEY', None)
        self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def freeze(self, base, record=True, opt_in=True):
        zrl.freeze(self.out, base=base, alias=ALIAS, size='8B', quantisation='Q4_K_M', card='test card',
                   data=self.data)
        if record:
            self.record(opt_in=opt_in)

    def record(self, opt_in=True, sha=None):
        r = {'gate': zrl.GATE, 'threshold': 'margin 0.10', 'metric': 'G', 'confirmed_by': 'test',
             'confirmed_at': '2026-12-09T00:00:00Z',
             'freeze_sha256': sha or hashlib.sha256((self.out / 'freeze.json').read_bytes()).hexdigest()}
        if opt_in:
            r['opt_in'] = 'local-reader-access (test)'
        (self.rec / f'{zrl.GATE}.json').write_text(json.dumps(r))

    def label(self, base, **kw):
        return zrl.label(self.out, base=base, record_root=self.rec, data=self.data, env_file=self.env, **kw)


# --- host, port, key, redirect ------------------------------------------------------------------------------------

class HostRule(unittest.TestCase):
    def test_loopback_and_named_host_pass(self):
        self.assertFalse(zrl.endpoint('http://127.0.0.1:8080/v1')['gateway'])
        self.assertFalse(zrl.endpoint('http://localhost:11434/v1')['gateway'])
        self.assertTrue(zrl.endpoint('http://192.168.0.94:9292/v1')['gateway'])

    def test_other_hosts_refused(self):
        for url in ('http://192.168.0.95:9292/v1', 'http://example.com/v1', 'https://api.openai.com/v1',
                    'http://10.0.0.1:9292/v1', 'ftp://127.0.0.1/v1'):
            with self.assertRaises(SystemExit, msg=url):
                zrl.endpoint(url)

    def test_port_rule(self):
        for url in ('http://192.168.0.94:9293/v1', 'http://192.168.0.94/v1', 'https://192.168.0.94/v1'):
            with self.assertRaises(SystemExit, msg=url):
                zrl.endpoint(url)

    def test_trailing_dot_host_is_the_gateway(self):
        with self.assertRaises(SystemExit):
            zrl.endpoint('http://192.168.0.94.:1234/v1')
        self.assertTrue(zrl.endpoint('http://192.168.0.94.:9292/v1')['gateway'])

    def test_key_only_to_gateway_and_never_logged(self):
        with tempfile.TemporaryDirectory() as t, FakeServer() as fs:
            fs.standard()
            env = Path(t) / '.env'
            env.write_text(f'LOCAL_LLM_API_KEY="{KEY}"\n')
            c = zrl.Client(fs.base, env_file=env)
            c.get_json('/v1/models')
            self.assertNotIn('Authorization', fs.srv.requests[-1]['headers'])
            with mock.patch.object(zrl, 'HOST', '127.0.0.1'), mock.patch.object(zrl, 'PORT', fs.port):
                c = zrl.Client(fs.base, env_file=env)
                c.get_json('/v1/models')
                self.assertEqual(fs.srv.requests[-1]['headers'].get('Authorization'), 'Bearer ' + KEY)
                self.assertNotIn(KEY, repr(c.__dict__.get('report', '')))

    def test_gateway_without_key_sends_no_chat(self):
        with tempfile.TemporaryDirectory() as t, FakeServer() as fs:
            fs.standard()
            with mock.patch.object(zrl, 'HOST', '127.0.0.1'), mock.patch.object(zrl, 'PORT', fs.port):
                c = zrl.Client(fs.base, env_file=Path(t) / 'none.env')
                self.assertIsNone(c.key)
                with self.assertRaises(SystemExit):
                    c.chat(ALIAS, 'synthetic')
            self.assertEqual(fs.chats, [])

    def test_no_redirect_followed(self):
        with FakeServer() as fs:
            fs.route('POST', '/v1/chat/completions',
                     lambda s, r: (302, {}, {'Location': f'http://127.0.0.1:{fs.port}/elsewhere'}))
            fs.route('GET', '/elsewhere', running())
            with self.assertRaises(zrl.EndpointDown):
                zrl.Client(fs.base).chat(ALIAS, 'synthetic')
            self.assertEqual([r['path'] for r in fs.srv.requests], ['/v1/chat/completions'])

    def test_no_proxy_used(self):
        with FakeServer() as fs, mock.patch.dict(os.environ, {'http_proxy': 'http://127.0.0.1:9',
                                                              'HTTP_PROXY': 'http://127.0.0.1:9'}):
            fs.standard()
            self.assertEqual(zrl.Client(fs.base).get_json('/running')[0], 200)

    def test_body_is_local_model_body_plus_max_tokens(self):
        with FakeServer() as fs:
            fs.standard()
            r = zrl.Client(fs.base).chat(ALIAS, 'synthetic prompt')
            self.assertEqual(fs.chats[0]['body'], {'model': ALIAS, 'temperature': 0, 'max_tokens': 4096,
                                                   'presence_penalty': 0,
                                                   'messages': [{'role': 'user', 'content': 'synthetic prompt'}]})
            self.assertNotIn('<think>', r['text'])
            self.assertEqual(zrl.TIMEOUT, 300)


# --- preflight ------------------------------------------------------------------------------------------------------

class Preflight(unittest.TestCase):
    def test_no_alias_sends_no_chat(self):
        with FakeServer() as fs:
            fs.standard()
            rep = zrl.preflight(fs.base)
            self.assertEqual(fs.chats, [])
            self.assertTrue(all(r['method'] == 'GET' for r in fs.srv.requests))
            self.assertIn('waiting', rep['outcome'])
            self.assertEqual(rep['models']['ids'], [ALIAS, 'someone-elses-model'])

    def test_alias_loaded_sends_only_fixed_prompt(self):
        with FakeServer() as fs:
            fs.standard(chat=lambda s, r: (200, {'choices': [{'message': {'content': 'ready'},
                                                              'finish_reason': 'stop'}]}, {}))
            rep = zrl.preflight(fs.base, alias=ALIAS)
            self.assertEqual(len(fs.chats), 1)
            self.assertEqual(fs.chats[0]['body']['messages'], [{'role': 'user', 'content': zrl.PREFLIGHT_PROMPT}])
            self.assertEqual(fs.chats[0]['body']['model'], ALIAS)
            self.assertEqual(rep['outcome'], 'answering')
            self.assertIsInstance(rep['chat']['seconds'], float)

    def test_alias_not_loaded_sends_nothing(self):
        for route in (running('someone-elses-model'), running(ALIAS, 'starting'),
                      running('c0.someone')):  # A201: an empty list is now 'card free' for the c0 alias
            with FakeServer() as fs:
                fs.standard()
                fs.route('GET', '/running', route)
                rep = zrl.preflight(fs.base, alias=ALIAS)
                self.assertEqual(fs.chats, [])
                self.assertIn('waiting', rep['outcome'])

    def test_loaded_state_unreadable_sends_nothing(self):
        for route in (None, lambda s, r: (200, b'not json', {}), lambda s, r: (200, {'other': 1}, {}),
                      lambda s, r: (401, {'error': 'no key'}, {})):
            with FakeServer() as fs:
                fs.standard()
                if route is None:
                    del fs.srv.routes[('GET', '/running')]
                else:
                    fs.route('GET', '/running', route)
                rep = zrl.preflight(fs.base, alias=ALIAS)
                self.assertEqual(fs.chats, [])
                self.assertIn('waiting', rep['outcome'])
                self.assertEqual(rep['loaded'], 'unreadable')

    def test_refused_endpoint_reports_waiting(self):
        with FakeServer() as fs:
            base = fs.base
        rep = zrl.preflight(base, alias=ALIAS)
        self.assertIn('waiting', rep['outcome'])
        self.assertEqual(rep['models']['error'], 'connection')

    def test_alias_not_listed_sends_nothing(self):
        with FakeServer() as fs:
            fs.standard()
            fs.route('GET', '/v1/models', models('someone-elses-model'))
            rep = zrl.preflight(fs.base, alias=ALIAS)
            self.assertEqual(fs.chats, [])
            self.assertIn('waiting', rep['outcome'])


# --- jobs and prompts -----------------------------------------------------------------------------------------------

class Jobs(unittest.TestCase):
    def test_jobs_in_window_order_chunks_of_minimax_limit(self):
        d = synthetic_data()
        jobs = zrl.jobs_of(d['wins'])
        self.assertEqual(zrl.CHUNK, zp.LIMITS['minimax'])
        self.assertEqual([(j['section'], j['chunk']) for j in jobs],
                         [(('doc-b', 's1', 0), (0, 6)), (('doc-b', 's1', 0), (6, 8)), (('doc-b', 's1', 1), (0, 3)),
                          (('doc-a', 's2', 0), (0, 2))])

    def test_prompt_equals_window_prompt(self):
        d = synthetic_data()
        for j in zrl.jobs_of(d['wins']):
            k, wi = (j['section'][0], j['section'][1]), j['section'][2]
            w = next(w for kk, i, w in d['wins'] if kk == k and i == wi)
            self.assertEqual(zrl.job_prompt(d, j), zp.window_prompt(d['views'][k], w, j['chunk'], d['rendered']))


# --- freeze and label -----------------------------------------------------------------------------------------------

class Label(Setup):
    def test_refuses_without_freeze_or_record(self):
        with FakeServer() as fs:
            fs.standard()
            with self.assertRaises(SystemExit):
                self.label(fs.base)
            self.freeze(fs.base, record=False)
            with self.assertRaises(SystemExit):
                self.label(fs.base)
            self.record(sha='0' * 64)
            with self.assertRaises(SystemExit):
                self.label(fs.base)
            self.assertEqual(fs.srv.requests, [])

    def test_freeze_once(self):
        with FakeServer() as fs:
            self.freeze(fs.base)
            with self.assertRaises(SystemExit):
                self.freeze(fs.base, record=False)
            f = json.loads((self.out / 'freeze.json').read_text())
            for k in ('module_sha256', 'host', 'port', 'timeout', 'max_tokens', 'preflight_prompt', 'model'):
                self.assertIn(k, f)
            self.assertEqual(f['model']['alias'], ALIAS)
            self.assertNotIn(KEY, (self.out / 'freeze.json').read_text())

    def test_refuses_when_frozen_setting_differs(self):
        with FakeServer() as fs:
            fs.standard()
            self.freeze(fs.base)
            for field, value in (('timeout', 120), ('max_tokens', 2048), ('preflight_prompt', 'x'),
                                 ('module_sha256', '0' * 64), ('base', 'http://127.0.0.1:1/v1')):
                f = json.loads((self.out / 'freeze.json').read_text())
                keep = f[field]
                f[field] = value
                (self.out / 'freeze.json').write_text(json.dumps(f))
                with self.assertRaises(SystemExit, msg=field):
                    self.label(fs.base)
                f[field] = keep
                (self.out / 'freeze.json').write_text(json.dumps(f))
            with self.assertRaises(SystemExit):
                self.label(f'http://localhost:{fs.port}/v1')  # a different endpoint from the frozen one
            self.assertEqual(fs.chats, [])

    def test_gateway_needs_opt_in_cited(self):
        with FakeServer() as fs, mock.patch.object(zrl, 'HOST', '127.0.0.1'), \
                mock.patch.object(zrl, 'PORT', fs.port):
            fs.standard()
            self.freeze(fs.base, opt_in=False)
            with self.assertRaises(SystemExit):
                self.label(fs.base)
            self.assertEqual(fs.chats, [])

    def test_full_run_and_key_never_logged(self):
        with FakeServer() as fs, mock.patch.object(zrl, 'HOST', '127.0.0.1'), \
                mock.patch.object(zrl, 'PORT', fs.port):
            fs.standard(chat=lambda s, r: (200, {'model': ALIAS, 'choices': [{'message': {'content':
                        'echo ' + KEY + '\n' + reply_for(s, r)[1]['choices'][0]['message']['content']},
                        'finish_reason': 'stop'}]}, {}))
            self.freeze(fs.base)
            got = self.label(fs.base)
            self.assertEqual(got['jobs'], 4)
            self.assertEqual(len(fs.chats), 4)
            for r in fs.chats:
                self.assertEqual(r['headers'].get('Authorization'), 'Bearer ' + KEY)
            for p in self.out.iterdir():
                self.assertNotIn(KEY, p.read_text())

    def test_stop_on_error_writes_no_outcome(self):
        def boom(code):
            return lambda s, r: (code, {'error': 'x'}, {})
        for kind in ('500', '401', '429', 'connection', 'timeout'):
            with self.subTest(kind=kind), FakeServer() as fs:
                self.setUp()
                fs.standard()
                patches = []
                if kind.isdigit():
                    fs.route('POST', '/v1/chat/completions', boom(int(kind)))
                elif kind == 'timeout':
                    fs.route('POST', '/v1/chat/completions', lambda s, r: ('sleep', 1.5, {}))
                    patches.append(mock.patch.object(zrl, 'TIMEOUT', 0.5))
                for p in patches:
                    p.start()
                try:
                    self.freeze(fs.base)
                    if kind == 'connection':
                        fs.route('POST', '/v1/chat/completions',
                                 lambda s, r: (_ for _ in ()).throw(ConnectionResetError()))
                    with self.assertRaises(SystemExit) as cm:
                        self.label(fs.base)
                    self.assertIn('waiting', str(cm.exception))
                    self.assertEqual(len(fs.chats), 1)  # one request, no retry
                    lines = list(mz._log(self.out / zrl.LOG))
                    self.assertFalse([x for x in lines if x.get('event') == 'outcome'])
                    self.assertFalse([x for x in lines if x.get('event') == 'attempt'])
                finally:
                    for p in patches:
                        p.stop()

    def test_unparsed_reply_is_failed_attempt(self):
        calls = {'n': 0}

        def chat(s, r):
            calls['n'] += 1
            if calls['n'] in (1, 2):
                return 200, {'choices': [{'message': {'content': 'no labels here'}, 'finish_reason': 'stop'}]}, {}
            if calls['n'] == 3:
                return reply_for(s, r, finish='length')
            return reply_for(s, r)
        with FakeServer() as fs:
            fs.standard(chat=chat)
            self.freeze(fs.base)
            self.label(fs.base)
            lines = list(mz._log(self.out / zrl.LOG))
            outs = [x for x in lines if x.get('event') == 'outcome']
            self.assertEqual(len(outs), 4)
            self.assertEqual(outs[0]['labels'], [None] * 6)  # three failed attempts: no labels
            self.assertEqual(outs[0]['attempts'], zrl.ATTEMPTS)
            self.assertTrue(all(x is not None for x in outs[1]['labels']))
            self.assertEqual(len(fs.chats), 3 + 3)

    def test_continues_from_log_and_resends_nothing_with_outcome(self):
        calls = {'n': 0}

        def chat(s, r):
            calls['n'] += 1
            if calls['n'] == 3:
                return 503, {'error': 'busy'}, {}
            if calls['n'] == 2:
                return 200, {'choices': [{'message': {'content': 'garbage'}, 'finish_reason': 'stop'}]}, {}
            return reply_for(s, r)
        with FakeServer() as fs:
            fs.standard(chat=chat)
            self.freeze(fs.base)
            with self.assertRaises(SystemExit):
                self.label(fs.base)
            first = [r['body']['messages'][0]['content'] for r in fs.chats]
            got = self.label(fs.base)
            second = [r['body']['messages'][0]['content'] for r in fs.chats][len(first):]
            self.assertNotIn(first[0], second)  # job 1 had an outcome: never re-sent
            self.assertEqual(second[0], first[1])  # job 2 goes on at its next attempt
            lines = list(mz._log(self.out / zrl.LOG))
            outs = [x for x in lines if x.get('event') == 'outcome']
            self.assertEqual(len(outs), 4)
            self.assertEqual(len({x['key'] for x in outs}), 4)
            self.assertEqual(outs[1]['attempts'], 2)  # one failed reply, the error is no attempt, then a parsed one
            self.assertEqual(got['jobs'], 4)
            n = len(fs.chats)
            self.label(fs.base)  # everything has an outcome: no request carrying a prompt
            self.assertEqual(len(fs.chats), n)

    def test_does_not_start_when_refused_or_alias_missing(self):
        with FakeServer() as fs:
            fs.standard()
            self.freeze(fs.base)
            fs.route('GET', '/running', running('someone-elses-model'))
            with self.assertRaises(SystemExit) as cm:
                self.label(fs.base)
            self.assertIn('waiting', str(cm.exception))
            fs.route('GET', '/v1/models', models('someone-elses-model'))
            fs.route('GET', '/running', running())
            with self.assertRaises(SystemExit):
                self.label(fs.base)
            self.assertEqual(fs.chats, [])
            base = fs.base
        with self.assertRaises(SystemExit) as cm:
            self.label(base)
        self.assertIn('waiting', str(cm.exception))


# --- figures, readings, beside --------------------------------------------------------------------------------------

def hand_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(z) / n) * (b.count(z) / n) for z in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


class Figures(unittest.TestCase):
    def built(self):
        rng = np.random.default_rng(5)
        docs = ['doc-z', 'doc-m', 'doc-a', 'doc-q', 'doc-c']  # draw order differs from sorted order
        order = [((d, 's'), p) for d in docs for p in range(6)]
        Z = ZONES + [OTHER]
        M, D, L = {}, {}, {}
        for x in order:
            m = Z[int(rng.integers(0, 4))]
            M[x] = m
            D[x] = m if rng.random() < 0.7 else Z[int(rng.integers(0, 4))]
            L[x] = m if rng.random() < 0.6 else Z[int(rng.integers(0, 4))]
        M[order[0]] = None
        L[order[1]] = None
        D[order[2]] = None
        return order, M, D, L

    def test_g_and_interval_by_hand(self):
        order, M, D, L = self.built()
        f = zrl.figures(order, M, D, L, draws=300)
        three = [x for x in order if M[x] is not None and D[x] is not None and L[x] is not None]
        lm = hand_kappa([L[x] for x in three], [M[x] for x in three])
        ld = hand_kappa([L[x] for x in three], [D[x] for x in three])
        md = hand_kappa([M[x] for x in three], [D[x] for x in three])
        self.assertAlmostEqual(f['kappa']['L,M'], lm, places=12)
        self.assertAlmostEqual(f['G'], min(lm, ld) - md, places=12)
        docs = sorted({x[0][0] for x in three})
        rng = np.random.default_rng(91000003)
        idx = rng.integers(0, len(docs), size=(300, len(docs)))
        Gs, dropped = [], 0
        for row in idx:
            xs = [x for di in row for x in three if x[0][0] == docs[di]]
            k = [hand_kappa([L[x] for x in xs], [M[x] for x in xs]), hand_kappa([L[x] for x in xs], [D[x] for x in xs]),
                 hand_kappa([M[x] for x in xs], [D[x] for x in xs])]
            if any(v != v for v in k):
                dropped += 1
                continue
            Gs.append(min(k[0], k[1]) - k[2])
        lo, hi = np.quantile(Gs, [0.025, 0.975])
        self.assertAlmostEqual(f['G_interval'][0], lo, places=10)
        self.assertAlmostEqual(f['G_interval'][1], hi, places=10)
        self.assertEqual(f['resamples_left_out'], dropped)
        self.assertEqual(f['n_docs'], 5)
        self.assertEqual(f['three_answered'], len(three))

    def test_nan_point_kappa_stops(self):
        order = [(('d', 's'), p) for p in range(4)]
        same = {x: ZONES[0] for x in order}
        with self.assertRaises(SystemExit):
            zrl.figures(order, same, same, same, draws=10)

    def test_readings_at_boundaries_in_order(self):
        R = zrl.READINGS
        self.assertEqual(zrl.reading_rule(0.1000000004, -0.05, 0.1), R[1])  # rounds to 0.1, not over
        self.assertEqual(zrl.reading_rule(0.100000001, 0.5, 0.9), R[0])  # over 0.10, read first
        self.assertEqual(zrl.reading_rule(0.10, -0.0999, 0.2), R[1])
        self.assertEqual(zrl.reading_rule(0.10, -0.10, 0.2), R[3])  # lower end not over -0.10
        self.assertEqual(zrl.reading_rule(0.0, -0.5, -0.1001), R[2])
        self.assertEqual(zrl.reading_rule(0.0, -0.5, -0.10), R[3])  # upper end not under -0.10
        self.assertEqual(R, ('the local model does not answer steadily on zones',
                             'the local model agrees with each cloud reader about as well as they agree with each other',
                             'the local model agrees with the cloud readers less than they agree with each other',
                             'cannot tell at this size'))

    def test_beside_table(self):
        x = [(('d1', 's'), i) for i in range(6)]
        agreed = [(x[0], 'zone-a'), (x[1], 'zone-a'), (x[2], 'zone-b'), (x[3], OTHER), (x[4], 'zone-b')]
        L = {x[0]: 'zone-a', x[1]: 'zone-b', x[2]: 'zone-b', x[3]: OTHER, x[4]: None, x[5]: 'zone-a'}
        b = zrl.beside_agreed(agreed, L, ZONES, {'d1': 'kind-1'})
        self.assertEqual(b['left_out'], 1)
        self.assertEqual(b['n'], 4)
        self.assertAlmostEqual(b['equal_share'], 3 / 4)
        Z = ZONES + [OTHER]
        t = b['table']['counts']
        self.assertEqual(b['table']['rows'], Z)
        self.assertEqual(len(t), 7)
        self.assertEqual(t[Z.index('zone-a')][Z.index('zone-a')], 1)
        self.assertEqual(t[Z.index('zone-b')][Z.index('zone-a')], 1)
        self.assertEqual(t[Z.index('zone-b')][Z.index('zone-b')], 1)
        self.assertEqual(t[6][6], 1)
        self.assertEqual(sum(map(sum, t)), 4)
        self.assertAlmostEqual(b['kappa'], hand_kappa(['zone-a', 'zone-b', 'zone-b', OTHER],
                                                      ['zone-a', 'zone-a', 'zone-b', OTHER]))
        self.assertAlmostEqual(b['kappa_per_kind']['kind-1'], b['kappa'])

    def test_changed_counts_stop(self):
        order = [(('d', 's'), p) for p in range(5)]
        lab = {p: {x: 'zone-a' for x in order} for p in ('minimax', 'deepseek')}
        both, agreed = order, [(x, 'zone-a') for x in order]
        zrl.check_counts(lab, both, agreed, want={'covered': 5, 'both': 5, 'agreed': 5})
        for want in ({'covered': 6, 'both': 5, 'agreed': 5}, {'covered': 5, 'both': 4, 'agreed': 5},
                     {'covered': 5, 'both': 5, 'agreed': 4}):
            with self.assertRaises(SystemExit):
                zrl.check_counts(lab, both, agreed, want=want)
        self.assertEqual(zrl.COUNTS, {'covered': 2500, 'both': 2441, 'agreed': 1622})


class Read(Setup):
    def test_read_refuses_before_outcomes_and_twice(self):
        calls = {'n': 0}

        def chat(s, r):
            calls['n'] += 1
            return (500, {}, {}) if calls['n'] == 2 else reply_for(s, r)
        with FakeServer() as fs:
            fs.standard(chat=chat)
            self.freeze(fs.base)
            with self.assertRaises(SystemExit):
                self.label(fs.base)
            with self.assertRaises(SystemExit):
                zrl.read(self.out, record_root=self.rec, data=self.data, draws=50)
            self.assertFalse((self.out / 'results.json').exists())
            self.label(fs.base)
            # make the cloud labels vary so kappa is a number
            Z = ZONES + [OTHER]
            for i, x in enumerate(self.data['order']):
                self.data['labels']['minimax'][x] = Z[i % 3]
                self.data['labels']['deepseek'][x] = Z[i % 3] if i % 4 else Z[(i + 1) % 3]
            got = zrl.read(self.out, record_root=self.rec, data=self.data, draws=50)
            text = (self.out / 'results.json').read_text()
            self.assertEqual(json.loads(text), got['results'])
            self.assertEqual(got['sha256'], hashlib.sha256(text.encode()).hexdigest())
            self.assertIn(got['results']['reading'][-1], zrl.READINGS)
            self.assertEqual(got['results']['kill']['rule'], zrl.KILL_RULE)
            self.assertEqual(got['results']['calls'], len(fs.chats) - 1)  # the 500 was no attempt
            with self.assertRaises(SystemExit):
                zrl.read(self.out, record_root=self.rec, data=self.data, draws=50)


class RetryRunningN2(Setup):
    """A202 (N2): ``/running`` shows another model on c0 between a failed attempt and the retry of the same job; the
    retry is not sent. Pins existing behaviour of ``label``'s attempt loop."""

    def test_retry_not_sent_when_c0_taken_after_failed_attempt(self):
        state = {'chats': 0}

        def chat(srv, req):
            state['chats'] += 1
            return reply_for(srv, req, finish='length')  # a failed attempt

        def run(srv, req):
            return running_many(('c0.intruder', 'ready'))(srv, req) if state['chats'] >= 1 else running()(srv, req)

        with FakeServer() as fs:
            fs.standard(chat=chat)
            fs.route('GET', '/running', run)
            self.freeze(fs.base)
            with self.assertRaises(SystemExit) as cm:
                self.label(fs.base)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(len(fs.chats), 1)
            self.assertEqual(sum(r['path'] == '/running' for r in fs.srv.requests), 2)
        log = [json.loads(x) for x in (self.out / zrl.LOG).read_text().splitlines()]
        self.assertFalse([r for r in log if r.get('event') == 'outcome'])


if __name__ == '__main__':
    unittest.main()


# --- the widened row's card rule (D-062): the named c0 alias may be requested while nothing runs on c0 ------------

C0 = 'c0.test-model'


def running_many(*pairs):
    return lambda srv, req: (200, {'running': [{'model': m, 'state': s} for m, s in pairs]}, {})


class CardRule(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {}, clear=False)
        p.start()
        os.environ.pop('LOCAL_LLM_API_KEY', None)
        self.addCleanup(p.stop)

    def serve(self, fs, run):
        fs.route('GET', '/v1/models', models(C0, 'c2.other', 'Other-split'))
        fs.route('GET', '/running', run)
        fs.route('POST', '/v1/chat/completions',
                 lambda s, r: (200, {'choices': [{'message': {'content': 'ready'}, 'finish_reason': 'stop'}]}, {}))

    def test_card_of(self):
        self.assertEqual(zrl.card_of('c0.qwen4-35b-a3b'), 'c0')
        self.assertEqual(zrl.card_of('c2.qwen3.8-27b-hq'), 'c2')
        self.assertIsNone(zrl.card_of('Qwen3.8-27B-split'))

    def test_c0_free_allows_the_named_alias(self):
        for run in (running_many(), running_many(('c2.other', 'ready')), running_many(('c1.x', 'starting'))):
            with FakeServer() as fs:
                self.serve(fs, run)
                c = zrl.Client(fs.base)
                self.assertEqual(zrl.loaded(c, C0)[0], 'card free')
                rep = zrl.preflight(fs.base, alias=C0)
                self.assertEqual(len(fs.chats), 1)
                self.assertEqual(fs.chats[0]['body']['messages'][0]['content'], zrl.PREFLIGHT_PROMPT)
                self.assertEqual(rep['outcome'], 'answering')

    def test_c0_occupied_waits(self):
        for run in (running_many(('c0.someone', 'ready')), running_many(('c0.someone', 'starting')),
                    running_many(('Other-split', 'ready')), running_many((C0, 'starting')),
                    running_many(('c2.other', 'ready'), ('no-card-model', 'ready'))):
            with FakeServer() as fs:
                self.serve(fs, run)
                rep = zrl.preflight(fs.base, alias=C0)
                self.assertEqual(fs.chats, [])
                self.assertIn('waiting', rep['outcome'])

    def test_c0_free_but_alias_not_listed_waits(self):
        with FakeServer() as fs:
            self.serve(fs, running_many())
            fs.route('GET', '/v1/models', models('c2.other'))
            rep = zrl.preflight(fs.base, alias=C0)
            self.assertEqual(fs.chats, [])
            self.assertIn('waiting', rep['outcome'])

    def test_free_rule_only_for_c0_aliases(self):
        with FakeServer() as fs:
            self.serve(fs, running_many())
            fs.route('GET', '/v1/models', models('c1.model', 'test-alias'))
            self.assertEqual(zrl.loaded(zrl.Client(fs.base), 'c1.model')[0], 'not loaded')
            self.assertEqual(zrl.loaded(zrl.Client(fs.base), 'test-alias')[0], 'not loaded')

    def test_c2_and_split_aliases_refused_before_any_request(self):
        for alias in ('c2.other', 'Other-split', 'c0.model-split', 'c1.model'):
            with FakeServer() as fs:
                self.serve(fs, running_many())
                with self.assertRaises(SystemExit):
                    zrl.preflight(fs.base, alias=alias)
                with self.assertRaises(SystemExit):
                    zrl.Client(fs.base).chat(alias, zrl.PREFLIGHT_PROMPT)
                self.assertEqual(fs.srv.requests, [])


class CardRuleLabel(Setup):
    def test_label_starts_on_free_c0_and_waits_when_occupied(self):
        with FakeServer() as fs:
            fs.route('GET', '/v1/models', models(C0))
            fs.route('GET', '/running', running_many(('c0.someone', 'ready')))
            fs.route('POST', '/v1/chat/completions', reply_for)
            zrl.freeze(self.out, base=fs.base, alias=C0, size='8B', quantisation='Q4', card='c0', data=self.data)
            self.record()
            with self.assertRaises(SystemExit) as cm:
                self.label(fs.base)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(fs.chats, [])
            fs.route('GET', '/running', running_many(('c2.other', 'ready')))
            self.label(fs.base)
            self.assertEqual(len(fs.chats), 4)
            self.assertTrue(all(r['body']['model'] == C0 for r in fs.chats))

    def test_freeze_refuses_c2_or_split_alias(self):
        for alias in ('c2.other', 'Other-split'):
            with self.assertRaises(SystemExit):
                zrl.freeze(self.out, base='http://127.0.0.1:1/v1', alias=alias, size='8B', quantisation='Q4',
                           card='c2', data=self.data)
            self.assertFalse((self.out / 'freeze.json').exists())


# --- repair A201 (D-063) ------------------------------------------------------------------------------------------

class AliasRuleD063(unittest.TestCase):
    def test_only_c0_prefixed_non_split_aliases_pass(self):
        self.assertEqual(zrl.check_alias('c0.qwen4-35b-a3b'), 'c0.qwen4-35b-a3b')
        for alias in ('qwen4-35b-a3b', 'test-alias', 'C2.x', 'C0.x', ' c0.x', 'c2.x', 'c1.x', 'c0.x-SPLIT',
                      'c0.Split', 'c0x', 'c0', '', None):
            with self.assertRaises(SystemExit, msg=repr(alias)):
                zrl.check_alias(alias)


class PresencePenaltyD063(unittest.TestCase):
    def test_fake_endpoint_receives_presence_penalty_zero(self):
        with FakeServer() as fs:
            fs.standard()
            zrl.Client(fs.base).chat(ALIAS, 'synthetic prompt')
            self.assertEqual(fs.chats[0]['body']['presence_penalty'], 0)

    def test_frozen_setting_includes_presence_penalty(self):
        self.assertEqual(zrl._settings('http://127.0.0.1:1/v1')['presence_penalty'], 0)


class KillD063(unittest.TestCase):
    def test_kill_at_040_boundary_and_nan(self):
        row = zrl.READINGS[1]
        self.assertEqual(zrl.reading_with_kill(0.3999999999, row), [zrl.KILL, row])
        self.assertEqual(zrl.reading_with_kill(0.40, row), [row])
        self.assertEqual(zrl.reading_with_kill(0.4000000001, row), [row])
        self.assertEqual(zrl.reading_with_kill(None, row), [row])
        self.assertEqual(zrl.reading_with_kill(float('nan'), row), [row])
        self.assertEqual(zrl.kill_outcome(0.3999999999), zrl.KILL)
        self.assertEqual(zrl.kill_outcome(0.40), 'not killed')
        self.assertEqual(zrl.kill_outcome(None), 'not computable')
        self.assertEqual(zrl.kill_outcome(float('nan')), 'not computable')


class KillInReadD063(Setup):
    def _run(self, chat, agree=True):
        with FakeServer() as fs:
            fs.standard(chat=chat)
            self.freeze(fs.base)
            self.label(fs.base)
        Z = ZONES + [OTHER]
        for i, x in enumerate(self.data['order']):
            self.data['labels']['minimax'][x] = Z[i % 3]
            self.data['labels']['deepseek'][x] = Z[i % 3] if i % 4 and agree else Z[(i + 1) % 3]
        return zrl.read(self.out, record_root=self.rec, data=self.data, draws=50)['results']

    def test_kill_first_when_kappa_agreed_under_040(self):
        res = self._run(reply_for)  # local labels unrelated to the agreed zones
        k = res['beside']['kappa']
        self.assertIsNotNone(k)
        self.assertLess(k, 0.40)
        self.assertEqual(res['reading'][0], zrl.KILL)
        self.assertEqual(len(res['reading']), 2)
        self.assertIn(res['reading'][1], zrl.READINGS)
        self.assertEqual(list(res)[1:3], ['kill', 'reading'])
        self.assertEqual(res['kill']['outcome'], zrl.KILL)
        self.assertEqual(res['kill']['kappa'], k)

    def test_not_computable_when_no_agreed_paragraph_answered(self):
        res = self._run(reply_for, agree=False)  # the cloud readers agree on no paragraph
        self.assertEqual(res['beside']['n'], 0)
        self.assertIsNone(res['beside']['kappa'])
        self.assertEqual(res['kill']['outcome'], 'not computable')
        self.assertIsNone(res['kill']['kappa'])
        self.assertEqual(len(res['reading']), 1)
        self.assertIn(res['reading'][0], zrl.READINGS)


class RunningPerRequestD063(Setup):
    def test_label_reads_running_before_every_chat_and_stops_when_c0_taken(self):
        state = {'chats': 0}

        def run(srv, req):
            return running_many(('c0.intruder', 'starting'))(srv, req) if state['chats'] >= 2 \
                else running()(srv, req)

        def chat(srv, req):
            state['chats'] += 1
            return reply_for(srv, req)

        with FakeServer() as fs:
            fs.standard(chat=chat)
            fs.route('GET', '/running', run)
            self.freeze(fs.base)
            with self.assertRaises(SystemExit) as cm:
                self.label(fs.base)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(len(fs.chats), 2)
            gets = [r['path'] for r in fs.srv.requests if r['path'] == '/running']
            self.assertEqual(len(gets), 3)  # one loaded() before each request, the third stops
        log = [json.loads(x) for x in (self.out / zrl.LOG).read_text().splitlines()]
        self.assertEqual([r['event'] for r in log], ['attempt', 'outcome', 'attempt', 'outcome'])

    def test_limits_name_the_hybrid_offload_and_race(self):
        self.assertTrue(any('blocks 18 to 39' in x and 'D-063' in x for x in zrl.LIMITS_TEXT))
        self.assertIn('race', zrl.label.__doc__)
