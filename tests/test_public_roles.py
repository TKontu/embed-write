"""BM-04 step 1: the public-roles harness (row BM-04 of docs/todo-08-evaluation.md, D-067). Invented abstracts only,
a fake OpenAI-compatible endpoint on loopback; no test touches the network or the dataset."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import public_roles as pr
from experiments import zone_reader_local as zrl
from tests.test_zone_reader_local import FakeServer, models, running

GATEWAY = 'http://192.168.0.94:9292/v1'

ALIAS = 'c0.qwen4-35b-a3b-iq4'
LABELS = ['background', 'objective', 'method', 'result', 'other']


def abstract(i, n, labels=None):
    labs = labels or [LABELS[j % 5] for j in range(n)]
    return {'abstract_id': f'id-{i}', 'sentences': [f'Invented sentence {j} of abstract {i}.' + ' word' * j
                                                     for j in range(n)],
            'labels': labs, 'confs': [1.0 if j % 2 == 0 else 0.6 for j in range(n)]}


def write_split(path, abstracts):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(a) + '\n' for a in abstracts), encoding='utf-8')


def reply(srv, req, finish='stop'):
    prompt = req['body']['messages'][0]['content']
    n = sum(1 for line in prompt.splitlines() if line[:1].isdigit() and '. ' in line[:5])
    text = '<think>x</think>' + '\n'.join(f'{i + 1}: {LABELS[i % 5]}' for i in range(n))
    return 200, {'model': ALIAS, 'choices': [{'message': {'content': text}, 'finish_reason': finish}]}, {}


def bad_reply(srv, req):
    return 200, {'model': ALIAS, 'choices': [{'message': {'content': 'no idea'}, 'finish_reason': 'stop'}]}, {}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.out = self.d / 'csabstruct'
        self.rec = self.d / 'records'
        self.rec.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def small(self, n_test=3):
        write_split(self.out / 'train.jsonl', [abstract(i, 4 + i % 3) for i in range(12)])
        write_split(self.out / 'dev.jsonl', [abstract(100, 3)])
        write_split(self.out / 'test.jsonl', [abstract(200 + i, 3 + i % 2) for i in range(n_test)])

    def frozen(self, base='http://127.0.0.1:9/v1', opt_in='D-067 item 2; test'):
        """A freeze over invented files and a confirmed record carrying its sha256 (patching the pinned facts)."""
        self.small()
        files = {s: hashlib.sha256((self.out / f'{s}.jsonl').read_bytes()).hexdigest() for s in pr.SPLITS}
        enc = self.d / 'enc'
        enc.mkdir(exist_ok=True)
        for n in pr.ENCODER_FILES:
            (enc / n).write_bytes(b'x')
        with mock.patch.dict(pr.SHA256, files, clear=True):
            f = pr.freeze(self.out, base, ALIAS, model_dir=enc)
        rec = {'gate': 'public_roles', 'threshold': 't', 'metric': 'm', 'confirmed_by': 'test',
               'confirmed_at': '2026-12-10T00:00:00Z', 'opt_in': opt_in,
               'freeze_sha256': pr.sha256(self.out / 'freeze.json')}
        (self.rec / 'public_roles.json').write_text(json.dumps(rec))
        return f


class Fetch(Base):
    def test_fetch_three_urls_https_get_once(self):
        self.assertEqual(len(pr.URLS), 3)
        for u in pr.URLS.values():
            self.assertTrue(u.startswith('https://raw.githubusercontent.com/allenai/sequential_sentence_classification/'
                                         'master/data/CSAbstruct/'))
        got = []

        class Opener:
            def open(self, req, timeout=None):
                got.append((req.get_method(), req.full_url))
                class R:
                    def __enter__(s):
                        return s
                    def __exit__(s, *a):
                        return False
                    def read(s):
                        return b'{}\n'
                return R()
        pr.fetch(self.out, opener=Opener())
        self.assertEqual(sorted(got), sorted(('GET', u) for u in pr.URLS.values()))
        self.assertTrue(all((self.out / f'{s}.jsonl').exists() for s in pr.SPLITS))
        with self.assertRaises(SystemExit):
            pr.fetch(self.out, opener=Opener())  # once only

    def test_fetch_refuses_other_host_or_http(self):
        with self.assertRaises(SystemExit):
            pr.check_fetch_url('http://raw.githubusercontent.com/x')
        with self.assertRaises(SystemExit):
            pr.check_fetch_url('https://example.com/x')


class Count(Base):
    def test_count_refuses_a_hash_difference(self):
        self.small()
        with self.assertRaises(SystemExit):
            pr.count(self.out)

    def test_count_refuses_a_count_difference(self):
        self.small()
        files = {s: hashlib.sha256((self.out / f'{s}.jsonl').read_bytes()).hexdigest() for s in pr.SPLITS}
        with mock.patch.dict(pr.SHA256, files, clear=True):
            with self.assertRaises(SystemExit):
                pr.count(self.out)
            have = pr.counts_of(self.out)
            with mock.patch.dict(pr.COUNTS, have, clear=True):
                self.assertEqual(pr.count(self.out)['counts'], have)

    def test_counts_layout(self):
        self.small()
        c = pr.counts_of(self.out)['test']
        self.assertEqual(c['abstracts'], 3)
        self.assertEqual(c['sentences'], 10)
        self.assertEqual(sum(c['labels'].values()), 10)
        self.assertEqual(list(c['labels']), LABELS)


class ArmA(Base):
    def test_one_hot_on_positions_not_ids(self):
        # ids that sort opposite to file order; rows coded by position within the abstract
        tr = [abstract(9, 3), abstract(1, 12)]
        tr[0]['abstract_id'], tr[1]['abstract_id'] = 'z', 'a'
        rows_tr, rows_te = pr.rows_of(tr), pr.rows_of([abstract(5, 2)])
        Xtr, Xte = pr.arm_a(rows_tr, rows_te)
        self.assertEqual(Xtr.shape[1], 45)
        self.assertTrue(((Xtr == 0) | (Xtr == 1)).all())
        self.assertTrue((Xtr.sum(1) == 5).all())
        first = Xtr[0]
        self.assertEqual(first[0], 1)            # index from start 0
        self.assertEqual(first[10 + 2], 1)       # index from end 2 (n=3)
        self.assertEqual(first[20 + 0], 1)       # fifth 0
        self.assertEqual(first[25 + 2], 1)       # count 3 (columns 1..15)
        last = Xtr[3 + 11]                       # sentence 11 of 12, abstract 'a'
        self.assertEqual(last[9], 1)             # start capped at 9
        self.assertEqual(last[10 + 0], 1)
        self.assertEqual(last[20 + 4], 1)        # min(4, floor(55/12)) = 4
        self.assertEqual(last[25 + 11], 1)
        self.assertEqual(Xte.shape, (2, 45))

    def test_count_and_fifth_caps(self):
        rows = pr.rows_of([abstract(1, 20)])
        X, _ = pr.arm_a(rows, rows)
        self.assertEqual(X[0][25 + 14], 1)       # count capped at 15
        self.assertEqual([int(np.argmax(x[20:25])) for x in X[:5]], [0, 0, 0, 0, 1])

    def test_centring_by_abstract(self):
        V = np.array([[1., 2.], [3., 4.], [10., 10.]])
        got = pr.centre(V, ['a', 'a', 'b'])
        np.testing.assert_allclose(got, [[-1, -1], [1, 1], [0, 0]])


class Figures(unittest.TestCase):
    def test_interval_over_abstracts_and_nan_left_out(self):
        y = ['a', 'b', 'a', 'b']
        got = pr.boot_kappa({'X': y}, y, [0, 0, 1, 1], seed=1, draws=50)
        self.assertEqual(got['X']['kappa'], 1.0)
        self.assertEqual(got['X']['interval'], [1.0, 1.0])
        one = pr.boot_kappa({'X': ['a', 'a', 'b', 'b']}, ['a', 'a', 'b', 'b'], [0, 0, 1, 1], seed=1, draws=50)
        self.assertGreater(one['X']['left_out'], 0)

    def test_fit_check_rule(self):
        a = {'kappa_B': 0.50, 'C_minus_A': 0.10}
        self.assertFalse(pr.fit_unstable(a, {'kappa_B': 0.52, 'C_minus_A': 0.08}))
        self.assertTrue(pr.fit_unstable(a, {'kappa_B': 0.5301, 'C_minus_A': 0.10}))
        self.assertTrue(pr.fit_unstable(a, {'kappa_B': 0.50, 'C_minus_A': 0.0699}))
        self.assertTrue(pr.fit_unstable(a, {'kappa_B': float('nan'), 'C_minus_A': 0.10}))
        self.assertEqual(pr.reading_p(a, [0.01, 0.2], unstable=True), pr.UNSTABLE)

    def test_reading_p(self):
        self.assertEqual(pr.reading_p({'kappa_B': 0.5, 'C_minus_A': 0.1}, [0.001, 0.2]), pr.READ_P[0])
        self.assertEqual(pr.reading_p({'kappa_B': 0.5, 'C_minus_A': 0.1}, [0.0, 0.2]), pr.READ_P[3])
        self.assertEqual(pr.reading_p({'kappa_B': 0.29, 'C_minus_A': 0.3}, [0.1, 0.5]), pr.READ_P[1])
        self.assertEqual(pr.reading_p({'kappa_B': 0.3, 'C_minus_A': 0.049}, [-0.1, 0.1]), pr.READ_P[2])
        self.assertEqual(pr.reading_p({'kappa_B': 0.4, 'C_minus_A': 0.07}, [0.01, 0.1]), pr.READ_P[3])

    def test_reading_l(self):
        self.assertEqual(pr.reading_l(0.11, 0.9, [0.8, 1]), pr.READ_L[0])
        self.assertEqual(pr.reading_l(0.10, 0.6, [0.5, 0.7]), pr.READ_L[1])
        self.assertEqual(pr.reading_l(0.0, 0.6, [0.49, 0.7]), pr.READ_L[3])
        self.assertEqual(pr.reading_l(0.0, 0.39, [0.3, 0.5]), pr.READ_L[2])

    def test_curve_prefix_ends(self):
        sizes = [300, 300, 300, 300]
        self.assertEqual(pr.prefix_ends(sizes, [800, 1000]), [3, 4])


class Prompt(unittest.TestCase):
    def test_prompt_numbers_sentences_and_names_labels(self):
        p = pr.prompt_for(['First invented.', 'Second invented.'])
        self.assertIn('1. First invented.', p)
        self.assertIn('2. Second invented.', p)
        for lab in LABELS:
            self.assertIn(lab, p)
        self.assertEqual(pr.prompt_sha256(), hashlib.sha256(pr.PROMPT.encode()).hexdigest())

    def test_invented_abstract_is_not_a_dataset_sentence(self):
        self.assertTrue(pr.INVENTED and all(isinstance(s, str) and s for s in pr.INVENTED))


class Freeze(Base):
    def test_freeze_contents_once(self):
        f = self.frozen()
        for k in ('module_sha256', 'files_sha256', 'alias', 'base', 'timeout', 'max_tokens', 'temperature',
                  'presence_penalty', 'prompt_sha256', 'seeds', 'encoder_sha256', 'cap', 'attempts'):
            self.assertIn(k, f)
        self.assertEqual(f['seeds'], {'probe_boot': 91000101, 'curve': 91000102, 'reader_boot': 91000103})
        self.assertEqual(f['alias'], ALIAS)
        self.assertEqual(f['cap'], 700)
        self.assertEqual(sorted(f['encoder_sha256']), sorted(pr.ENCODER_FILES))
        with self.assertRaises(SystemExit):
            self.frozen()

    def test_freeze_refuses_other_alias(self):
        # pinned hashes patched as frozen() does, so only the alias rule can refuse
        self.small()
        files = {s: hashlib.sha256((self.out / f'{s}.jsonl').read_bytes()).hexdigest() for s in pr.SPLITS}
        enc = self.d / 'enc'
        enc.mkdir(exist_ok=True)
        for n in pr.ENCODER_FILES:
            (enc / n).write_bytes(b'x')
        with mock.patch.dict(pr.SHA256, files, clear=True):
            for a in ('c2.qwen4-35b-a3b-iq4', 'c0.qwen4-split-b', 'qwen4-35b-a3b-iq4'):
                with self.assertRaises(SystemExit) as cm:
                    pr.freeze(self.out, 'http://127.0.0.1:9/v1', a, model_dir=enc)
                self.assertIn('alias', str(cm.exception))
                self.assertIn(repr(a), str(cm.exception))
                self.assertFalse((self.out / 'freeze.json').exists())


class Refusals(Base):
    def test_each_refuses_without_confirmed_record(self):
        self.frozen()
        (self.rec / 'public_roles.json').unlink()
        for call in (lambda: pr.probe(self.out, record_root=self.rec, embedder=object()),
                     lambda: pr.label(self.out, 'http://127.0.0.1:9/v1', record_root=self.rec),
                     lambda: pr.read(self.out, record_root=self.rec)):
            with self.assertRaises(SystemExit) as cm:
                call()
            self.assertIn('refused', str(cm.exception))

    def test_each_refuses_on_other_freeze_sha(self):
        self.frozen()
        r = json.loads((self.rec / 'public_roles.json').read_text())
        r['freeze_sha256'] = '0' * 64
        (self.rec / 'public_roles.json').write_text(json.dumps(r))
        for call in (lambda: pr.probe(self.out, record_root=self.rec, embedder=object()),
                     lambda: pr.label(self.out, 'http://127.0.0.1:9/v1', record_root=self.rec),
                     lambda: pr.read(self.out, record_root=self.rec)):
            with self.assertRaises(SystemExit):
                call()

    def test_each_refuses_when_module_changed(self):
        self.frozen()
        with mock.patch.object(pr, 'module_sha256', return_value='f' * 64):
            for call in (lambda: pr.probe(self.out, record_root=self.rec, embedder=object()),
                         lambda: pr.label(self.out, 'http://127.0.0.1:9/v1', record_root=self.rec),
                         lambda: pr.read(self.out, record_root=self.rec)):
                with self.assertRaises(SystemExit) as cm:
                    call()
                self.assertIn('module', str(cm.exception))

    def test_read_refuses_under_226_outcomes(self):
        self.frozen()
        with self.assertRaises(SystemExit) as cm:
            pr.read(self.out, record_root=self.rec)
        self.assertIn('226', str(cm.exception))


class Probe(Base):
    def test_probe_runs_on_invented_vectors_once(self):
        from experiments import epistemic_corpus as ec
        self.frozen()
        rng = np.random.default_rng(0)
        fake = lambda emb, texts: rng.normal(size=(len(texts), 8)).astype(np.float32)
        with mock.patch.object(ec, 'vectors', side_effect=fake), mock.patch.object(pr, 'CURVE', (10, 20, 10 ** 6)):
            got = pr.probe(self.out, record_root=self.rec, embedder=object(), model_dir=self.d / 'enc', draws=20)
        self.assertIn(got['reading'], pr.READ_P + (pr.UNSTABLE,))
        self.assertEqual(set(got['figures']), {'A', 'B', 'C', 'C-A'})
        self.assertEqual(got['curve'][2]['abstracts'], None)
        self.assertIn('B', got['fit_check']['cross_entropy_step400'])
        self.assertEqual(len(json.loads((self.out / 'probe.json').read_text())['predictions']['B']), 10)
        with self.assertRaises(SystemExit):
            pr.probe(self.out, record_root=self.rec, embedder=object(), model_dir=self.d / 'enc')


class LabelBase(Base):
    def setUp(self):
        super().setUp()
        for p in (mock.patch.object(pr, 'JOBS', 3), mock.patch.dict(os.environ, {}, clear=False)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop('LOCAL_LLM_API_KEY', None)
        self.nokey = self.d / 'empty.env'
        self.nokey.write_text('')

    def run_label(self, srv, **kw):
        return pr.label(self.out, srv.base, record_root=self.rec, **kw)


class Label(LabelBase):
    def test_loaded_once_before_every_chat_and_invented_first(self):
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', running(ALIAS))
            s.route('POST', '/v1/chat/completions', reply)
            self.frozen(base=s.base)
            with mock.patch.object(pr, 'JOBS', 3):
                calls = []
                real = zrl.loaded
                with mock.patch.object(zrl, 'loaded', side_effect=lambda c, a: calls.append(a) or real(c, a)):
                    got = self.run_label(s)
            self.assertEqual(len(s.chats), 4)  # invented + 3 jobs
            self.assertEqual(len(calls), 4)
            seq = [r['method'] for r in s.srv.requests]
            for i, m in enumerate(seq):
                if m == 'POST':
                    self.assertEqual(s.srv.requests[i - 1]['path'], '/running')
            first = s.chats[0]['body']['messages'][0]['content']
            self.assertIn(pr.INVENTED[0], first)
            self.assertEqual(s.chats[0]['body']['model'], ALIAS)
            self.assertEqual(s.chats[0]['body']['temperature'], 0)
            self.assertTrue(got['done'])
            self.assertTrue((self.out / 'reader' / 'done.json').exists())
            with self.assertRaises(SystemExit):
                self.run_label(s)  # a second run is refused
            self.assertEqual(len(s.chats), 4)

    def test_not_sendable_stops_with_nothing_logged(self):
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', running('c0.other-model'))
            s.route('POST', '/v1/chat/completions', reply)
            self.frozen(base=s.base)
            with mock.patch.object(pr, 'JOBS', 3):
                with self.assertRaises(SystemExit) as cm:
                    self.run_label(s)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(s.chats, [])
            log = self.out / 'reader' / pr.LOG
            self.assertFalse(log.exists() and log.read_text().strip())

    def test_continuation_never_resends_and_invented_once(self):
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', running(ALIAS))
            s.route('POST', '/v1/chat/completions', reply)
            self.frozen(base=s.base)
            n = {'k': 0}

            def flaky(srv, req):
                n['k'] += 1
                return (500, {}, {}) if n['k'] == 3 else reply(srv, req)
            s.route('POST', '/v1/chat/completions', flaky)
            with mock.patch.object(pr, 'JOBS', 3):
                with self.assertRaises(SystemExit):
                    self.run_label(s)
                s.route('POST', '/v1/chat/completions', reply)
                self.run_label(s)
            texts = [c['body']['messages'][0]['content'] for c in s.chats]
            self.assertEqual(sum(pr.INVENTED[0] in t for t in texts), 1)
            self.assertEqual(len(s.chats), 5)  # invented, job1, job2 (500), job2, job3
            outs = [r for r in map(json.loads, (self.out / 'reader' / pr.LOG).read_text().splitlines())
                    if r['event'] == 'outcome']
            self.assertEqual(len(outs), 3)

    def test_failed_attempts_and_cap(self):
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', running(ALIAS))
            s.route('POST', '/v1/chat/completions', bad_reply)
            self.frozen(base=s.base)
            with mock.patch.object(pr, 'JOBS', 3):
                got = self.run_label(s)
            self.assertEqual(len(s.chats), 1 + 3 * pr.ATTEMPTS)
            outs = [r for r in map(json.loads, (self.out / 'reader' / pr.LOG).read_text().splitlines())
                    if r['event'] == 'outcome']
            self.assertTrue(all(o['labels'] is None for o in outs))
            self.assertTrue(got['done'])

    def test_cap_stops_without_done_mark(self):
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', running(ALIAS))
            s.route('POST', '/v1/chat/completions', bad_reply)
            self.frozen(base=s.base)
            with mock.patch.object(pr, 'JOBS', 3), mock.patch.object(pr, 'CAP', 5):
                got = self.run_label(s)
            self.assertEqual(len(s.chats), 5)
            sent = [r for r in map(json.loads, (self.out / 'reader' / pr.LOG).read_text().splitlines())
                    if r['event'] == 'sent']
            self.assertEqual(len(sent), 5)
            self.assertTrue(got['capped'])
            self.assertFalse((self.out / 'reader' / 'done.json').exists())

    def test_gateway_needs_opt_in(self):
        self.frozen(base='http://192.168.0.94:9292/v1', opt_in=' ')
        with mock.patch.object(pr, 'JOBS', 3), mock.patch.object(zrl.Client, '_open',
                                                                 side_effect=AssertionError('no request')):
            with self.assertRaises(SystemExit) as cm:
                pr.label(self.out, 'http://192.168.0.94:9292/v1', record_root=self.rec)
        self.assertIn('opt_in', str(cm.exception))


def fake_gateway(log_path=None, seen=None):
    """A stand-in for ``Client._open`` on the gateway base: no socket is opened."""
    def _open(self, url, data=None):
        if url.endswith('/v1/models'):
            return 200, json.dumps({'data': [{'id': ALIAS}]}).encode()
        if url.endswith('/running'):
            return 200, json.dumps({'running': [{'model': ALIAS, 'state': 'ready'}]}).encode()
        body = json.loads(data)
        if seen is not None:
            seen.append(body)
        _, payload, _ = reply(None, {'body': body})
        return 200, json.dumps(payload).encode()
    return _open


class LabelRepair(LabelBase):
    """Repair 1 of PR #1177."""

    def test_gateway_without_key_refused_before_lock_and_log(self):
        self.frozen(base=GATEWAY)
        rdir = self.out / 'reader'
        with mock.patch.object(zrl, 'loaded', return_value=('loaded', {})), \
                mock.patch.object(zrl.Client, '_open', side_effect=AssertionError('no request')):
            with self.assertRaises(SystemExit) as cm:
                pr.label(self.out, GATEWAY, record_root=self.rec, env_file=self.nokey)
        self.assertIn('LOCAL_LLM_API_KEY', str(cm.exception))
        self.assertFalse((rdir / pr.LOG).exists())
        self.assertFalse((rdir / 'running.lock').exists())
        seen = []
        with mock.patch.dict(os.environ, {'LOCAL_LLM_API_KEY': 'sk-test-key'}), \
                mock.patch.object(zrl.Client, '_open', fake_gateway(seen=seen)):
            got = pr.label(self.out, GATEWAY, record_root=self.rec)
        self.assertTrue(got['done'])
        self.assertIn(pr.INVENTED[0], seen[0]['messages'][0]['content'])
        self.assertEqual(len(seen), 4)

    def test_unterminated_log_tail_refused(self):
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', running(ALIAS))
            s.route('POST', '/v1/chat/completions', reply)
            self.frozen(base=s.base)
            log = self.out / 'reader' / pr.LOG
            log.parent.mkdir(parents=True)
            body = json.dumps({'event': 'sent', 'key': 'invented', 'attempt': 1}) + '\n{"event": "sen'
            log.write_text(body)
            with self.assertRaises(SystemExit) as cm:
                self.run_label(s)
            self.assertIn('newline', str(cm.exception))
            self.assertEqual(log.read_text(), body)
            self.assertEqual(s.srv.requests, [])
            self.assertFalse((self.out / 'reader' / 'running.lock').exists())

    def _refreeze(self, **change):
        f = json.loads((self.out / 'freeze.json').read_text())
        f.update(change)
        (self.out / 'freeze.json').write_text(json.dumps(f))
        r = json.loads((self.rec / 'public_roles.json').read_text())
        r['freeze_sha256'] = pr.sha256(self.out / 'freeze.json')
        (self.rec / 'public_roles.json').write_text(json.dumps(r))

    def test_label_refuses_wrong_alias_in_freeze(self):
        for a in ('c2.qwen4-35b-a3b-iq4', 'c0.qwen4-35b-a3b'):
            with self.subTest(a=a), FakeServer() as s:
                s.route('GET', '/v1/models', models(a))
                s.route('GET', '/running', running(a))
                s.route('POST', '/v1/chat/completions', reply)
                if (self.out / 'freeze.json').exists():
                    (self.out / 'freeze.json').unlink()
                self.frozen(base=s.base)
                self._refreeze(alias=a)
                with self.assertRaises(SystemExit) as cm:
                    self.run_label(s)
                self.assertIn('alias', str(cm.exception))
                self.assertEqual(s.srv.requests, [])

    def test_label_refuses_any_frozen_setting_difference(self):
        changes = {'timeout': 1, 'max_tokens': 1, 'temperature': 1, 'presence_penalty': 1, 'attempts': 9,
                   'cap': 9, 'jobs': 9, 'prompt_sha256': '0' * 64}
        for k, v in changes.items():
            with self.subTest(k=k), FakeServer() as s:
                s.route('GET', '/v1/models', models(ALIAS))
                s.route('GET', '/running', running(ALIAS))
                s.route('POST', '/v1/chat/completions', reply)
                if (self.out / 'freeze.json').exists():
                    (self.out / 'freeze.json').unlink()
                self.frozen(base=s.base)
                self._refreeze(**{k: v})
                with self.assertRaises(SystemExit) as cm:
                    self.run_label(s)
                self.assertIn(k, str(cm.exception))
                self.assertEqual(s.srv.requests, [])

    def test_result_reports_invented_parse(self):
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', running(ALIAS))
            s.route('POST', '/v1/chat/completions', bad_reply)
            self.frozen(base=s.base)
            got = self.run_label(s)
        self.assertIs(got['invented_parsed'], False)
        self.assertTrue(got['done'])

    def test_result_reports_invented_parsed_true(self):
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', running(ALIAS))
            s.route('POST', '/v1/chat/completions', reply)
            self.frozen(base=s.base)
            got = self.run_label(s)
        self.assertIs(got['invented_parsed'], True)

    def test_sent_line_written_before_each_request(self):
        log = []
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', running(ALIAS))

            def check(srv, req):
                lines = (self.out / 'reader' / pr.LOG).read_text().splitlines()
                log.append(json.loads(lines[-1]))
                return reply(srv, req)
            s.route('POST', '/v1/chat/completions', check)
            self.frozen(base=s.base)
            self.run_label(s)
        self.assertEqual(len(log), 4)
        self.assertTrue(all(r['event'] == 'sent' for r in log))
        self.assertEqual([r['key'] for r in log], ['invented', 'job:0', 'job:1', 'job:2'])

    def test_not_sendable_mid_job_stops_nothing_logged_for_it(self):
        n = {'k': 0}

        def run(srv, req):
            n['k'] += 1
            return running(ALIAS if n['k'] <= 2 else 'c0.other-model')(srv, req)
        with FakeServer() as s:
            s.route('GET', '/v1/models', models(ALIAS))
            s.route('GET', '/running', run)
            s.route('POST', '/v1/chat/completions', bad_reply)
            self.frozen(base=s.base)
            with self.assertRaises(SystemExit) as cm:
                self.run_label(s)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(len(s.chats), 2)  # invented and job:0 attempt 1
        rows = [json.loads(x) for x in (self.out / 'reader' / pr.LOG).read_text().splitlines()]
        sent = [r for r in rows if r['event'] == 'sent']
        self.assertEqual([(r['key'], r['attempt']) for r in sent], [('invented', 1), ('job:0', 1)])
        self.assertFalse(any(r.get('key') == 'job:0' and r['event'] == 'outcome' for r in rows))


class Redirect(unittest.TestCase):
    def test_default_opener_refuses_redirect_on_loopback(self):
        with FakeServer() as s:
            s.route('GET', '/x', lambda srv, req: (302, {}, {'Location': s.base + '/elsewhere'}))
            s.route('GET', '/v1/elsewhere', lambda srv, req: (200, {}, {}))
            with self.assertRaises(SystemExit) as cm:
                pr.default_opener().open(f'http://127.0.0.1:{s.port}/x', timeout=5)
            self.assertIn('redirect', str(cm.exception))
            self.assertEqual([r['path'] for r in s.srv.requests], ['/x'])


class Read(LabelBase):
    def labelled(self, s):
        s.route('GET', '/v1/models', models(ALIAS))
        s.route('GET', '/running', running(ALIAS))
        s.route('POST', '/v1/chat/completions', reply)
        self.frozen(base=s.base)
        self.run_label(s)

    def probe_json(self, n=10, sha=None):
        preds = [LABELS[i % 5] for i in range(n)]
        (self.out / 'probe.json').write_text(json.dumps(
            {'freeze_sha256': sha or pr.sha256(self.out / 'freeze.json'),
             'predictions': {'A': preds, 'B': preds, 'C': list(reversed(preds))}}))

    def counts(self):
        return mock.patch.dict(pr.COUNTS, {'test': dict(pr.COUNTS['test'], sentences=10)})

    def test_read_positive_path_on_invented_data(self):
        with FakeServer() as s:
            self.labelled(s)
        self.probe_json()
        with self.counts():
            got = pr.read(self.out, record_root=self.rec, draws=50)
        for k in ('kappa', 'interval', 'unanswered_share', 'recall', 'reading'):
            self.assertIn(k, got)
        self.assertEqual(len(got['interval']), 2)
        self.assertEqual(got['unanswered_share'], 0.0)
        self.assertEqual(set(got['recall']), set(LABELS))
        for k in ('kappa_confs_1', 'kappa_L_B', 'kappa_L_C'):
            self.assertIsNotNone(got['beside'][k])
        self.assertIn(got['reading'], pr.READ_L)
        with self.counts(), self.assertRaises(SystemExit):
            pr.read(self.out, record_root=self.rec, draws=50)

    def test_read_refuses_without_probe(self):
        with FakeServer() as s:
            self.labelled(s)
        with self.counts(), self.assertRaises(SystemExit) as cm:
            pr.read(self.out, record_root=self.rec, draws=50)
        self.assertIn('probe.json', str(cm.exception))

    def test_read_refuses_probe_of_other_freeze_or_length(self):
        with FakeServer() as s:
            self.labelled(s)
        for kw, word in (({'sha': '0' * 64}, 'freeze_sha256'), ({'n': 9}, '10')):
            self.probe_json(**kw)
            with self.subTest(kw=kw), self.counts(), self.assertRaises(SystemExit) as cm:
                pr.read(self.out, record_root=self.rec, draws=50)
            self.assertIn(word, str(cm.exception))
        self.assertFalse((self.out / 'results.json').exists())

    def test_read_uses_jobs(self):
        self.assertEqual(pr.JOBS, 3)  # patched; the module value is 226
        self.frozen()
        with self.assertRaises(SystemExit) as cm:
            pr.read(self.out, record_root=self.rec)
        self.assertIn('0 of 3', str(cm.exception))


class Limits(unittest.TestCase):
    def test_cap_arithmetic(self):
        self.assertEqual(pr.CAP, 700)
        self.assertEqual(pr.JOBS, 226)
        self.assertEqual(pr.JOBS * pr.ATTEMPTS, 678)

    def test_last_limit_equals_row(self):
        self.assertEqual(pr.LIMITS_TEXT[-1],
                         "LLM-built on the reader's side, no expert and no operator judged anything")


if __name__ == '__main__':
    unittest.main()
