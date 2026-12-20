"""BM-06 (R313/A613): the comparison of embedding candidates, on invented abstracts and fake encoders only."""
import contextlib
import email.message
import hashlib
import io
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.request
import urllib.response

import numpy as np

from experiments import public_encoders as pe
from experiments import public_roles as pr
from experiments import public_roles_fit

QWEN, NOMIC, BGE = 'qwen3-embedding-0.6b', 'modernbert-embed-base', 'bge-m3'
WORDS = {'background': 'lamps were often yellow', 'objective': 'we ask whether lamps matter',
         'method': 'forty people read pages', 'result': 'reading was faster', 'other': 'the plan is online'}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def abstracts(tag, n):
    """Invented abstracts; every sentence names its split, abstract and place."""
    got = []
    for a in range(n):
        labels = [pr.LABELS[(a + i) % 5] for i in range(3 + a % 3)]
        got.append({'sentences': [f'{WORDS[lab]} {tag} {a} {i}' for i, lab in enumerate(labels)],
                    'labels': labels, 'confs': [1.0] * len(labels)})
    return got


class FakeEncoder:
    """Vectors that carry the role with a strength of their own; counts what it is asked to encode."""
    dims = 12

    def __init__(self, name, strength, environment=None, fail_after=None, broken=None):
        self.name, self.strength, self.fail_after, self.broken = name, strength, fail_after, broken
        self.environment = environment or {'device': pe.CARD, 'number_format': 'float32',
                                           'versions': pe.VERSIONS['gpu']}
        self.seen, self.calls = [], 0

    def encode(self, texts):
        self.calls += 1
        self.seen.append(list(texts))
        dataset = [t for t in texts if any(f' {s} ' in t for s in pr.SPLITS)]
        if self.fail_after is not None and dataset:
            if self.fail_after == 0:
                raise RuntimeError('power cut')
            self.fail_after -= 1
        V = np.stack([self._one(t) for t in texts])
        if self.broken == 'batch' and len(texts) > 1:
            V[0, 0] += 0.5
        if self.broken == 'nan' and dataset:
            V[0, 0] = np.nan
        return V.astype(np.float32), 0

    def _one(self, text):
        noise = np.random.default_rng(int(digest(text.encode())[:8], 16)).normal(size=self.dims) * 0.3
        v = noise + 1.0
        for k, lab in enumerate(pr.LABELS):
            if text.startswith(WORDS[lab]):
                v[k] += self.strength
        for i, triple in enumerate(pe.INVENTED):
            if text in triple and self.broken != 'meaning':
                v[:] = 0.01 * noise
                v[i if text != triple[2] else 11 - i] += 1
            elif text in triple:
                v[:] = 0.01 * noise
                v[i if text != triple[1] else 11 - i] += 1
        return v

    def peak_bytes(self):
        return 1000 + self.calls


class Response(io.BytesIO):
    def __init__(self, data, url):
        super().__init__(data)
        self.url = url

    def geturl(self):
        return self.url


class Opener:
    def __init__(self, files, land=None):
        self.files, self.land, self.asked = files, land, []

    def open(self, request, timeout=None):
        self.asked.append(request)
        name = request.full_url.rsplit('/', 1)[1]
        return Response(self.files[name], self.land or request.full_url)


class World(unittest.TestCase):
    """A small invented copy of everything on disk, with the pins changed to it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.at = pe.Paths(data=root / 'data', out=root / 'data' / 'bm06', models=root / 'models',
                           record=root / 'public_encoders.json')
        self.at.data.mkdir()
        self.rows = {'train': abstracts('train', 20), 'dev': abstracts('dev', 6), 'test': abstracts('test', 5)}
        # one train abstract repeats a read sentence; one abstract repeats itself
        self.rows['train'][3]['sentences'][0] = self.rows['dev'][0]['sentences'][0]
        self.write_data()
        self.contents = {QWEN: {'config.json': b'{"a": 1}', 'model.safetensors': b'weights-q'},
                         NOMIC: {'config.json': b'{"b": 2}', 'model.safetensors': b'weights-n'}}
        pins = {}
        for name, files in self.contents.items():
            pins[name] = {**pe.CANDIDATES[name], 'files': {
                f: {'bytes': len(d), 'sha256': digest(d), 'git_blob': None} for f, d in files.items()}}
        base = {'model.onnx': b'onnx', 'tokenizer.json': b'tok'}
        for name, files in {**self.contents, BGE: base}.items():
            (self.at.models / name).mkdir(parents=True)
            for f, d in files.items():
                (self.at.models / name / f).write_bytes(d)
        for target, value in ((patch.object(pe, 'CANDIDATES', pins), None),
                              (patch.object(pe, 'BASELINE_SHA256', {f: digest(d) for f, d in base.items()}), None)):
            target.start()
            self.addCleanup(target.stop)
        self.encoders = {BGE: FakeEncoder(BGE, 0.4, {'device': 'cpu', 'number_format': 'float32',
                                                     'versions': pe.VERSIONS['cpu']}),
                         QWEN: FakeEncoder(QWEN, 4.0), NOMIC: FakeEncoder(NOMIC, 0.4)}

    def write_data(self):
        for s, rows in self.rows.items():
            (self.at.data / f'{s}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        sha = {s: pr.sha256(self.at.data / f'{s}.jsonl') for s in pr.SPLITS}
        for name, value in (('SHA256', sha), ('COUNTS', pr.counts_of(self.at.data))):
            p = patch.object(pr, name, value)
            p.start()
            self.addCleanup(p.stop)

    def encode(self, name, merged=lambda p: True):
        return pe.encode(name, self.at, load=lambda n, at: self.encoders[n], merged=merged)

    def refuses(self, text, call, *args, **kw):
        with self.assertRaises(SystemExit) as caught:
            call(*args, **kw)
        self.assertIn(text, str(caught.exception))

    def run_all(self):
        pe.freeze(self.at)
        for name in (BGE, QWEN, NOMIC):
            self.encode(name)
        return pe.evaluate(self.at, merged=lambda p: True)


class PinTests(unittest.TestCase):
    def test_the_rows_models_and_bars(self):
        q, n = pe.CANDIDATES[QWEN], pe.CANDIDATES[NOMIC]
        self.assertEqual((q['repo'], q['revision']),
                         ('Qwen/Qwen3-Embedding-0.6B', '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'))
        self.assertEqual((n['repo'], n['revision']),
                         ('nomic-ai/modernbert-embed-base', 'd556a88e332558790b210f7bdbe87da2fa94a8d8'))
        self.assertEqual((q['pooling'], q['padding_side'], q['prefix']), ('last_token', 'left', ''))
        self.assertEqual((n['pooling'], n['padding_side'], n['prefix']), ('mean', 'right', 'search_document: '))
        self.assertEqual({q['licence'], n['licence']}, {'apache-2.0'})
        self.assertEqual(pe.BARS, {'better': 0.03, 'no_better': 0.01})
        self.assertEqual((pe.L2, public_roles_fit.TOL, public_roles_fit.MAX_ITER, pe.DRAWS, pe.K),
                         (0.01, 1e-5, 20_000, 2000, 5))

    def test_no_python_file_and_only_what_loading_needs(self):
        for spec in pe.CANDIDATES.values():
            self.assertFalse([f for f in spec['files'] if f.endswith('.py') or '/' in f])
            self.assertIn('model.safetensors', spec['files'])
            for pin in spec['files'].values():
                self.assertRegex(pin['sha256'], r'^[0-9a-f]{64}$')

    def test_the_baseline_is_bm04s_encoder(self):
        self.assertEqual(set(pe.BASELINE_SHA256), set(pr.ENCODER_FILES))
        self.assertEqual((pe.BATCH, pe.BLOCK % pe.BATCH), (32, 0))


class FetchTests(World):
    def setUp(self):
        super().setUp()
        self.files = {}
        for name, files in self.contents.items():
            self.files.update(files if name == QWEN else {})
            for f in files:
                (self.at.models / name / f).unlink()
        self.opener = self.by_repo()

    def by_repo(self, land=None, change=None):
        contents, asked = self.contents, []

        class ByRepo:
            def open(self, request, timeout=None):
                asked.append(request)
                name = QWEN if '/Qwen/' in request.full_url else NOMIC
                f = request.full_url.rsplit('/', 1)[1]
                data = contents[name][f]
                return Response(change(f, data) if change else data, land or request.full_url)
        got = ByRepo()
        got.asked = asked
        return got

    def test_fetches_exactly_the_pinned_files_and_sends_nothing_of_ours(self):
        got = pe.fetch_models(self.at, self.opener)
        self.assertEqual(len(self.opener.asked), 4)
        for r in self.opener.asked:
            self.assertTrue(r.full_url.startswith('https://huggingface.co/'))
            self.assertRegex(r.full_url, r'/resolve/(97b0c614|d556a88e)[0-9a-f]{32}/')
            self.assertEqual((r.get_method(), r.data), ('GET', None))
            self.assertEqual(dict(r.header_items()), {'User-agent': pe.AGENT})
        self.assertNotRegex(pe.AGENT.lower(), r'tuomo|embed-write|tkontu|@')
        self.assertEqual((self.at.models / QWEN / 'model.safetensors').read_bytes(), b'weights-q')
        self.assertEqual(got[QWEN]['model.safetensors']['sha256'], digest(b'weights-q'))
        again = self.by_repo()
        pe.fetch_models(self.at, again)
        self.assertEqual(again.asked, [])

    def test_refuses_other_hosts_plain_http_ports_and_logins(self):
        for url in ('https://example.org/x', 'http://huggingface.co/x', 'https://huggingface.co.evil.org/x',
                    'https://127.0.0.1/x', 'http://localhost/x', 'https://huggingface.co:8443/x',
                    'https://me:secret@huggingface.co/x', 'ftp://huggingface.co/x', '', None):
            with self.subTest(url=url):
                self.refuses('refused', pe.check_url, url)
        for host in pe.HOSTS:
            pe.check_url(f'https://{host}/x?y=1')

    def chain(self, location):
        """A real opener over a fake https handler: the first answer redirects."""
        class Https(urllib.request.HTTPSHandler):
            asked = []

            def https_open(self, request):
                self.asked.append(request)
                first = len(self.asked) == 1
                headers = email.message.Message()
                if first:
                    headers['Location'] = location
                got = urllib.response.addinfourl(io.BytesIO(b'' if first else b'ok'), headers, request.full_url,
                                                 302 if first else 200)
                got.msg = 'x'
                return got
        handler = Https()
        handler.asked = []
        return pe.build_opener(handler), handler

    def test_follows_a_pinned_redirect_without_extra_headers(self):
        opener, handler = self.chain(f'https://{pe.HOSTS[1]}/blob?sig=1')
        request = urllib.request.Request('https://huggingface.co/a', headers={'User-Agent': pe.AGENT,
                                                                           'Authorization': 'Bearer never'})
        self.assertEqual(opener.open(request).read(), b'ok')
        self.assertEqual(handler.asked[1].full_url, f'https://{pe.HOSTS[1]}/blob?sig=1')
        self.assertNotIn('Authorization', dict(handler.asked[1].header_items()))

    def test_refuses_an_unlisted_redirect_and_one_to_plain_http(self):
        for location in ('https://cdn.example.org/blob', f'http://{pe.HOSTS[1]}/blob', 'http://127.0.0.1/blob'):
            with self.subTest(location=location):
                opener, handler = self.chain(location)
                self.refuses('refused', opener.open, 'https://huggingface.co/a')
                self.assertEqual(len(handler.asked), 1)

    def test_refuses_where_the_answer_came_from_another_host(self):
        self.refuses('refused', pe.fetch_models, self.at, self.by_repo(land='https://example.org/x'))

    def test_refuses_size_and_hash_and_keeps_no_file(self):
        for change, text in ((lambda f, d: d + b'!', 'bytes'), (lambda f, d: d[:-1], 'bytes'),
                             (lambda f, d: b'X' * len(d), 'sha256')):
            with self.subTest(text=text):
                self.refuses(text, pe.fetch_models, self.at, self.by_repo(change=change))
                self.assertEqual(list((self.at.models / QWEN).iterdir()), [])

    def test_compares_the_publishers_git_hash(self):
        data = self.contents[QWEN]['config.json']
        pin = pe.CANDIDATES[QWEN]['files']['config.json']
        pin['git_blob'] = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
        pe.fetch_models(self.at, self.opener)
        (self.at.models / QWEN / 'config.json').unlink()
        pin['git_blob'] = '0' * 40
        self.refuses('publisher', pe.fetch_models, self.at, self.by_repo())

    def test_refuses_an_unexpected_or_changed_file(self):
        stray = self.at.models / NOMIC / 'modeling.py'
        stray.write_text('x')
        self.refuses('unexpected', pe.fetch_models, self.at, self.opener)
        self.assertEqual(self.opener.asked, [])
        stray.unlink()
        (self.at.models / NOMIC / 'config.json').write_bytes(b'other')
        self.refuses('sha256', pe.fetch_models, self.at, self.opener)


class CountTests(World):
    def test_counts_the_inputs(self):
        got = pe.count(self.at)
        sizes = {s: sum(len(r['sentences']) for r in rows) for s, rows in self.rows.items()}
        self.assertEqual(got['inputs']['sentences'], sum(sizes.values()))
        self.assertEqual(got['inputs']['read_sentences'], sizes['dev'] + sizes['test'])
        self.assertEqual(got['inputs']['read_abstracts'], 11)
        self.assertEqual(got['inputs']['left_out_of_the_pool'], 1)
        self.assertEqual(got['inputs']['pool'], sizes['train'] - 1)

    def test_refuses_another_hash_or_count(self):
        counts = {**pr.COUNTS, 'dev': {**pr.COUNTS['dev'], 'sentences': 1}}
        with patch.object(pr, 'COUNTS', counts):
            self.refuses('counts differ', pe.count, self.at)
        with (self.at.data / 'test.jsonl').open('a') as fh:
            fh.write('\n')
        self.refuses('sha256 differs', pe.count, self.at)


class ReadingTests(unittest.TestCase):
    def test_every_bar(self):
        better, none, undecided = pe.READINGS
        for diff, low, want in ((0.03, 1e-9, better), (0.03, 0.0, undecided), (0.0299999, 0.01, undecided),
                                (0.5, -0.1, undecided), (0.01, 0.005, undecided), (0.0099999, 0.005, none),
                                (0.0, -0.1, none), (-0.4, -0.5, none), (0.02, -0.01, undecided)):
            with self.subTest(diff=diff, low=low):
                self.assertEqual(pe.reading(diff, low), want)

    def test_readings_use_unrounded_values(self):
        self.assertEqual(pe.reading(0.02999999999, 0.01), pe.READINGS[2])
        self.assertEqual(pe.reading(0.00999999999, 0.0), pe.READINGS[1])

    def test_a_fit_that_did_not_converge_comes_first(self):
        for diff, low in ((0.5, 0.4), (-0.5, -0.6), (0.02, 0.0)):
            self.assertEqual(pe.reading(diff, low, converged=False), 'not decided: the fit did not converge')

    def test_refuses_what_is_not_a_number(self):
        for diff, low in ((math.nan, 0.1), (0.1, math.nan), (None, 0.1), (0.1, None), (math.inf, 0.1), (True, 0.1)):
            with self.subTest(diff=diff, low=low), self.assertRaises(SystemExit):
                pe.reading(diff, low)

    def test_consequence_covers_every_pair(self):
        better, none, undecided = pe.READINGS
        self.assertEqual(pe.consequence(better, better), pe.CONSEQUENCES[0])
        self.assertEqual(pe.consequence(none, none), pe.CONSEQUENCES[1])
        seen = {(a, b): pe.consequence(a, b) for a in (*pe.READINGS, pe.NOT_CONVERGED) for b in pe.READINGS}
        self.assertEqual(sum(v == pe.CONSEQUENCES[2] for v in seen.values()), 10)
        with self.assertRaises(SystemExit):
            pe.consequence('good', better)


class FigureTests(unittest.TestCase):
    def test_macro_f1_by_hand(self):
        y = ['background', 'background', 'method', 'result', 'other', 'objective']
        p = ['background', 'method', 'method', 'result', 'result', 'background']
        # background 2*1/(2+2) = 1/2, objective 0, method 2/(1+2) = 2/3, result 2/(1+2) = 2/3, other 0
        C = pe.confusion(p, y, [0, 0, 0, 1, 1, 1], 2)
        self.assertEqual(C.shape, (2, 5, 5))
        self.assertAlmostEqual(float(pe.macro_f1(C.sum(0))), (1 / 2 + 2 / 3 + 2 / 3) / 5)

    def test_a_role_never_predicted_counts_as_zero_also_when_it_is_absent(self):
        C = pe.confusion(['method', 'method'], ['method', 'method'], [0, 0], 1)
        self.assertAlmostEqual(float(pe.macro_f1(C.sum(0))), 1 / 5)

    def test_neighbours_ties_go_to_the_earlier_sentence(self):
        P = np.array([[0., 1], [1, 0], [1, 0], [0, 1], [1, 0], [1, 0], [1, 0], [1, 0]])
        self.assertEqual(pe.neighbours(np.array([[1., 0]]), P).tolist(), [[1, 2, 4, 5, 6]])
        self.assertEqual(pe.neighbours(np.array([[0., 0]]), P).tolist(), [[0, 1, 2, 3, 4]])
        nudged = P.copy()
        nudged[7] *= 1 + 2e-16  # the same sentence, one rounding step apart
        self.assertEqual(pe.neighbours(np.array([[1., 0]]), nudged).tolist(), [[1, 2, 4, 5, 6]])

    def test_neighbours_in_blocks_are_the_same(self):
        rng = np.random.default_rng(1)
        Q, P = pe.unit(rng.normal(size=(23, 6)))[0], pe.unit(rng.normal(size=(40, 6)))[0]
        want = np.argsort(-(Q @ P.T), axis=1, kind='stable')[:, :5]
        for block in (1, 7, 23, 100):
            self.assertEqual(pe.neighbours(Q, P, block).tolist(), want.tolist())

    def test_p_at_5_by_hand_with_an_excluded_duplicate(self):
        texts = ['a', 'same', 'b', 'c', 'd', 'e', 'f']
        keep = pe.pool_rows(texts, ['x', 'same'])
        self.assertEqual(keep.tolist(), [0, 2, 3, 4, 5, 6])
        roles = np.array([pr.LABELS.index(r) for r in
                          ['method', 'result', 'method', 'result', 'method', 'other', 'method']])
        P = np.array([[1.0, 0], [1, 0], [.9, .1], [.8, .2], [.7, .3], [.6, .4], [0, 1]])
        near = keep[pe.neighbours(np.array([[1.0, 0]]), P[keep])]
        self.assertEqual(near.tolist(), [[0, 2, 3, 4, 5]])
        self.assertEqual(pe.hits(near, roles, np.array([pr.LABELS.index('method')])).tolist(), [3])

    def test_the_exclusion_compares_the_exact_text(self):
        self.assertEqual(pe.pool_rows(['A b', 'a b', 'a  b'], ['a b']).tolist(), [0, 2])

    def test_unit_keeps_a_vector_of_rounding_noise_at_zero(self):
        got, zero = pe.unit(np.array([[3.0, 4], [0, 0], [1e-9, 0]]))
        self.assertEqual(got.tolist(), [[0.6, 0.8], [0, 0], [0, 0]])
        self.assertEqual(zero, 2)

    def test_draws_are_over_whole_abstracts_and_shared(self):
        W = pe.draw_weights(7)
        self.assertEqual(W.shape, (2000, 7))
        self.assertTrue((W.sum(1) == 7).all())
        idx = np.random.default_rng(pe.SEED).integers(0, 7, (2000, 7))
        self.assertEqual(W[3].tolist(), np.bincount(idx[3], minlength=7).tolist())
        self.assertTrue((W == pe.draw_weights(7)).all())

    def test_dev_and_test_abstracts_are_never_confused(self):
        rows = {'dev': abstracts('dev', 4), 'test': abstracts('test', 3)}
        read = pe.read_rows(rows)
        self.assertEqual(sorted({r['abs'] for r in read}), list(range(7)))
        for r in read:
            self.assertEqual(r['split'], 'dev' if r['abs'] < 4 else 'test')
            number = r['abs'] - (0 if r['split'] == 'dev' else 4)
            self.assertIn(f" {r['split']} {number} ", r['text'])


class PoolingTests(unittest.TestCase):
    hidden = np.arange(24, dtype=float).reshape(2, 4, 3)

    def test_last_token_with_padding_on_either_side(self):
        right, left = np.array([[1, 1, 0, 0], [1, 1, 1, 1]]), np.array([[0, 0, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(pe.pool('last_token', self.hidden, right).tolist(),
                         [self.hidden[0, 1].tolist(), self.hidden[1, 3].tolist()])
        self.assertEqual(pe.pool('last_token', self.hidden, left).tolist(),
                         [self.hidden[0, 3].tolist(), self.hidden[1, 3].tolist()])

    def test_mean_with_padding_on_either_side(self):
        for mask, rows in ((np.array([[1, 1, 0, 0], [1, 1, 1, 1]]), slice(0, 2)),
                           (np.array([[0, 0, 1, 1], [1, 1, 1, 1]]), slice(2, 4))):
            got = pe.pool('mean', self.hidden, mask)
            np.testing.assert_allclose(got, [self.hidden[0, rows].mean(0), self.hidden[1].mean(0)])

    def test_an_unknown_rule_refuses(self):
        with self.assertRaises(SystemExit):
            pe.pool('cls', self.hidden, np.ones((2, 4), int))


class FreezeTests(World):
    def test_verify_gives_ok_and_the_record_carries_the_freeze(self):
        pe.freeze(self.at)
        got = pe.verify_freeze(self.at)
        self.assertTrue(got['ok'])
        record = json.loads(self.at.record.read_text())
        self.assertEqual(record['freeze_sha256'], pr.sha256(self.at.out / 'freeze.json'))
        self.assertEqual((record['status'], record['dataset_texts_encoded'], record['gpu_runs']), ('frozen', 0, 0))
        for python, names in ((pe.CPU_PYTHON, ('encode_bge-m3', 'evaluate')),
                              (pe.GPU_PYTHON, (f'encode_{QWEN}', f'encode_{NOMIC}'))):
            for n in names:
                self.assertIn(python, record['step2_commands'][n])
        for command in record['step2_commands'].values():
            self.assertNotRegex(command, r'-c "')
            self.assertIn('embed-write BM-06', command)

    def test_a_changed_byte_anywhere_refuses(self):
        pe.freeze(self.at)
        for path in (self.at.data / 'dev.jsonl', self.at.models / QWEN / 'config.json',
                     self.at.models / BGE / 'model.onnx', self.at.out / 'freeze.json', self.at.record):
            with self.subTest(path=path.name):
                held = path.read_bytes()
                path.write_bytes(held + b' \n')
                with self.assertRaises(SystemExit):
                    pe.verify_freeze(self.at)
                path.write_bytes(held)
        with patch.object(pe, 'code_hashes', return_value={'x.py': '0'}):
            self.refuses('code', pe.verify_freeze, self.at)
        pe.verify_freeze(self.at)

    def test_a_second_freeze_needs_an_empty_step_2(self):
        pe.freeze(self.at)
        pe.freeze(self.at)
        (self.at.out / 'results.json').write_text('{}')
        self.refuses('step 2', pe.freeze, self.at)
        self.refuses('step 2', pe.verify_freeze, self.at)
        (self.at.out / 'results.json').unlink()
        (self.at.out / 'stray.txt').write_text('x')
        self.refuses('unknown', pe.verify_freeze, self.at)

    def test_the_files_of_bm04_and_bm05_stay_untouched(self):
        other = self.at.data / 'freeze.json'
        other.write_text('bm04')
        self.run_all()
        self.assertEqual(other.read_text(), 'bm04')
        self.assertEqual({p.name for p in self.at.data.iterdir()},
                         {'train.jsonl', 'dev.jsonl', 'test.jsonl', 'freeze.json', 'bm06'})


class CheckTests(unittest.TestCase):
    def test_passes_and_reports(self):
        got = pe.check_encoder(FakeEncoder(QWEN, 1).encode)
        self.assertLessEqual(got['largest_difference_alone_or_in_a_batch'], pe.BATCH_TOLERANCE)
        self.assertEqual(len(got['triples']), len(pe.INVENTED))

    def test_stops_on_wrong_meaning_and_on_batch_dependence(self):
        for broken, text in (('meaning', 'paraphrase'), ('batch', 'batch')):
            with self.subTest(broken=broken), self.assertRaises(SystemExit) as caught:
                pe.check_encoder(FakeEncoder(QWEN, 1, broken=broken).encode)
            self.assertIn(text, str(caught.exception))

    def test_the_invented_texts_differ_in_length_and_fill_one_batch(self):
        texts = [t for triple in pe.INVENTED for t in triple]
        self.assertEqual(len(set(texts)), len(texts))
        self.assertLessEqual(len(texts), pe.BATCH)
        self.assertGreater(max(map(len, texts)), 2 * min(map(len, texts)))


class EncodeTests(World):
    def setUp(self):
        super().setUp()
        small = patch.object(pe, 'BLOCK', 8)  # before the freeze, which pins it
        small.start()
        self.addCleanup(small.stop)
        pe.freeze(self.at)

    def dataset_texts(self, encoder):
        return [t for call in encoder.seen for t in call if any(f' {s} ' in t for s in pr.SPLITS)]

    def test_refuses_without_a_matching_merged_record(self):
        self.refuses('origin/main', self.encode, QWEN, merged=lambda p: False)
        held = self.at.record.read_text()
        self.at.record.write_text(held.replace('"frozen"', '"draft"'))
        self.refuses('record', self.encode, QWEN)
        self.at.record.unlink()
        self.refuses('record', self.encode, QWEN)
        self.assertEqual(self.encoders[QWEN].seen, [])

    def test_the_check_comes_before_any_text_of_the_dataset(self):
        self.encoders[QWEN] = FakeEncoder(QWEN, 1, broken='meaning')
        self.refuses('paraphrase', self.encode, QWEN)
        self.assertEqual(self.dataset_texts(self.encoders[QWEN]), [])

    def test_a_candidate_needs_the_card_the_format_and_the_versions(self):
        good = self.encoders[QWEN].environment
        for change in ({'device': 'cpu'}, {'device': 'NVIDIA RTX A2000 12GB'}, {'number_format': 'float16'},
                       {'versions': {**pe.VERSIONS['gpu'], 'torch': '1.0'}}):
            with self.subTest(change=change):
                self.encoders[QWEN] = FakeEncoder(QWEN, 1, {**good, **change})
                self.refuses('needs', self.encode, QWEN)
                self.assertEqual(self.encoders[QWEN].seen, [])

    def test_encodes_every_sentence_once_shortest_first(self):
        got = self.encode(QWEN)
        want = [t for s in pr.SPLITS for r in self.rows[s] for t in r['sentences']]
        self.assertEqual(sorted(self.dataset_texts(self.encoders[QWEN])), sorted(want))
        self.assertEqual(got['sentences'], len(want))
        self.assertEqual(got['words'], sum(len(t.split()) for t in want))
        self.assertAlmostEqual(got['seconds_for_1000_words'], got['seconds'] / got['words'] * 1000)
        self.assertGreater(got['peak_bytes'], 1000)
        blocks = [c for c in self.encoders[QWEN].seen if c and c[0] in want]
        self.assertTrue(all(len(b) <= 8 and [len(t) for t in b] == sorted(len(t) for t in b) for b in blocks))
        self.refuses('already', self.encode, QWEN)

    def test_continues_after_an_interruption_without_encoding_twice(self):
        self.encoders[QWEN] = FakeEncoder(QWEN, 1, fail_after=3)
        with self.assertRaises(RuntimeError):
            self.encode(QWEN)
        first = self.dataset_texts(self.encoders[QWEN])[:24]
        self.encoders[QWEN] = FakeEncoder(QWEN, 1)
        got = self.encode(QWEN)
        self.assertFalse(set(first) & set(self.dataset_texts(self.encoders[QWEN])))
        self.assertEqual(len(got['sessions']), 2)

    def test_never_mixes_two_runs(self):
        self.encoders[QWEN] = FakeEncoder(QWEN, 1, fail_after=1)
        with self.assertRaises(RuntimeError):
            self.encode(QWEN)
        other = {**self.encoders[QWEN].environment, 'cuda': 'another'}
        self.encoders[QWEN] = FakeEncoder(QWEN, 1, other)
        self.refuses('never mixed', self.encode, QWEN)
        (self.at.out / f'encode-{QWEN}' / 'run.json').unlink()
        self.encoders[QWEN] = FakeEncoder(QWEN, 1)
        self.refuses('another run', self.encode, QWEN)

    def test_refuses_vectors_that_are_not_finite(self):
        self.encoders[QWEN] = FakeEncoder(QWEN, 1, broken='nan')
        self.refuses('finite', self.encode, QWEN)
        self.assertFalse((self.at.out / f'encode-{QWEN}' / 'done.json').exists())

    def test_no_socket_to_another_host(self):
        class Calls(FakeEncoder):
            def encode(self, texts):
                socket.create_connection(('192.0.2.1', 443), timeout=0.01)
        self.encoders[QWEN] = Calls(QWEN, 1)
        with self.assertRaises(PermissionError):
            self.encode(QWEN)

    def test_one_encode_of_a_model_at_a_time(self):
        with pe.run_lock(self.at.out / f'encode-{QWEN}'):
            self.refuses('running', self.encode, QWEN)

    def test_the_baseline_gets_the_batches_bm04s_encoder_makes(self):
        """Blocks cut from the length order give the same batches as one call over the split."""
        from experiments import epistemic_corpus as ec

        class Batches:
            dims, seen = 2, []

            def embed(self, texts, level):
                from service.vectors import LevelVector
                self.seen.append(list(texts))
                return [LevelVector(level, (1.0, 0.0)) for _ in texts]
        texts = [f'{"x" * (k * 7 % 90)} {k}' for k in range(150)]
        whole, parts = Batches(), Batches()
        whole.seen, parts.seen = [], []
        ec.vectors(whole, texts)
        for block in pe.blocks_of(texts, 2 * ec.BATCH):
            ec.vectors(parts, [texts[i] for i in block])
        self.assertEqual(parts.seen, whole.seen)


class EvaluateTests(World):
    def test_a_full_pass_on_invented_abstracts(self):
        got = self.run_all()
        n = pe.count(self.at)['inputs']['read_sentences']
        self.assertEqual(set(got['candidates']), {QWEN, NOMIC})
        strong = got['candidates'][QWEN]
        self.assertEqual(strong['task1']['reading'], pe.READINGS[0])
        self.assertEqual(strong['task2']['reading'], pe.READINGS[0])
        self.assertEqual(strong['consequence'], pe.CONSEQUENCES[0])
        for name in (BGE, QWEN, NOMIC):
            arm = got['arms'][name]
            self.assertTrue(arm['fit']['converged'])
            self.assertEqual(set(arm['beside']['dev_test_apart']), {'dev', 'test'})
            self.assertEqual(set(arm['beside']['roles']), set(pr.LABELS))
        self.assertEqual(got['left_out_of_the_pool'], 1)
        self.assertIn('seconds_for_1000_words', got['candidates'][QWEN]['beside'])
        stored = json.loads((self.at.out / 'results.json').read_text())
        self.assertEqual(len(stored['predictions'][QWEN]['roles']), n)
        self.assertEqual(np.array(stored['predictions'][QWEN]['neighbours']).shape, (n, 5))
        self.assertNotIn('forty people', (self.at.out / 'results.json').read_text())
        self.refuses('already', pe.evaluate, self.at, merged=lambda p: True)

    def test_the_figures_can_be_computed_again_from_what_is_stored(self):
        got = self.run_all()
        stored = json.loads((self.at.out / 'results.json').read_text())
        read = pe.read_rows(self.rows)
        y = [r['label'] for r in read]
        train = [lab for r in self.rows['train'] for lab in r['labels']]
        for name in (BGE, QWEN, NOMIC):
            near = stored['predictions'][name]['neighbours']
            share = np.mean([[train[j] == lab for j in row] for row, lab in zip(near, y)])
            self.assertAlmostEqual(got['arms'][name]['task2']['p_at_5'], float(share))
            roles = stored['predictions'][name]['roles']
            f1 = [2 * sum(a == b == k for a, b in zip(roles, y)) / max(1, roles.count(k) + y.count(k))
                  for k in pr.LABELS]
            self.assertAlmostEqual(got['arms'][name]['task1']['macro_f1'], sum(f1) / 5)

    def test_task_1_is_bm05s_fit_on_centred_unit_vectors(self):
        self.run_all()
        stored = json.loads((self.at.out / 'results.json').read_text())
        train = pr.rows_of(self.rows['train'])
        read = pe.read_rows(self.rows)
        enc = self.encoders[QWEN]

        def centred(rows):
            V = enc.encode([r['text'] for r in rows])[0].astype(float)
            return pr.centre(V / np.linalg.norm(V, axis=1, keepdims=True), [r['abs'] for r in rows])
        X, Z = centred(train), centred(read)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        W, b, info = public_roles_fit.minimise((X - mu) / sd, np.array([pr.LABELS.index(r['label']) for r in train]), 5)
        self.assertTrue(info['converged'])
        want = [pr.LABELS[i] for i in (((Z - mu) / sd) @ W + b).argmax(1)]
        self.assertEqual(stored['predictions'][QWEN]['roles'], want)

    def test_a_fit_that_does_not_converge_decides_task_1_only(self):
        real = public_roles_fit.minimise
        calls = []

        def stops_early(X, y, classes, l2, max_iter):
            calls.append(1)
            return real(X, y, classes, l2, 1 if len(calls) == 1 else max_iter)  # the baseline is fitted first
        with patch.object(public_roles_fit, 'minimise', stops_early):
            got = self.run_all()
        for name in (QWEN, NOMIC):
            self.assertEqual(got['candidates'][name]['task1']['reading'], pe.NOT_CONVERGED)
        self.assertEqual(got['candidates'][QWEN]['task2']['reading'], pe.READINGS[0])
        self.assertEqual(got['candidates'][QWEN]['consequence'], pe.CONSEQUENCES[2])

    def test_refuses_an_unfinished_or_changed_encoding(self):
        pe.freeze(self.at)
        for name in (BGE, QWEN):
            self.encode(name)
        merged = dict(merged=lambda p: True)
        self.refuses(NOMIC, pe.evaluate, self.at, **merged)
        self.encode(NOMIC)
        self.refuses('origin/main', pe.evaluate, self.at, merged=lambda p: False)
        block = sorted((self.at.out / f'encode-{QWEN}').glob('*.npz'))[0]
        held = block.read_bytes()
        block.write_bytes(held + b'x')
        self.refuses('changed', pe.evaluate, self.at, **merged)
        block.write_bytes(held)
        (self.at.models / NOMIC / 'model.safetensors').write_bytes(b'other!!!!')
        self.refuses('sha256', pe.evaluate, self.at, **merged)
        self.assertFalse((self.at.out / 'results.json').exists())

    def test_every_repository_file_that_runs_is_pinned(self):
        used = set()

        def trace(frame, event, arg):
            f = frame.f_code.co_filename
            if f.startswith(str(pe.REPO)) and '/tests/' not in f and frame.f_code.co_name != '<module>':
                used.add(str(Path(f).relative_to(pe.REPO)))
        sys.setprofile(trace)
        try:
            self.run_all()
        finally:
            sys.setprofile(None)
        pinned = set(pe.code_hashes())
        self.assertLessEqual(used, pinned)
        self.assertIn('experiments/public_encoders.py', pinned)
        self.assertLessEqual({'service/candidates.py', 'experiments/epistemic_corpus.py'}, pinned)


class CommandTests(World):
    def test_the_command_line(self):
        where = ['--data', str(self.at.data), '--out', str(self.at.out), '--models', str(self.at.models),
                 '--record', str(self.at.record)]
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            for cmd in ('count', 'freeze', 'verify-freeze'):
                self.assertEqual(pe.main([cmd, *where]), 0)
        self.assertNotIn('forty people', shown.getvalue())
        self.refuses('origin/main', pe.main, ['evaluate', *where])

    def test_merged_compares_with_origin_main(self):
        repo = self.at.data.parent / 'repo'
        repo.mkdir()

        def git(*args):
            subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.org', *args], cwd=repo, check=True,
                           capture_output=True)
        record = repo / 'public_encoders.json'
        record.write_text('{"status": "frozen"}')
        git('init', '-q')
        git('add', '.')
        git('commit', '-q', '-m', 'x')
        self.assertFalse(pe.merged_on_main(record))  # committed, but no origin/main holds it
        git('update-ref', 'refs/remotes/origin/main', 'HEAD')
        self.assertTrue(pe.merged_on_main(record))
        record.write_text('{"status": "frozen" }')
        self.assertFalse(pe.merged_on_main(record))


if __name__ == '__main__':
    unittest.main()
