"""BM-02 step 1: the public check of the two support checkers (row BM-02 of docs/todo-08-evaluation.md, D-155).

Invented claims and abstracts only, invented scorers, an archive built in memory; no test opens the dataset, loads a
model or touches the network."""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CARD = 'NVIDIA GeForce RTX 3090'
NAN, INF = float('nan'), float('inf')
pc = None


def repository_files(names, repo=REPO) -> set:
    """The files of the checkout among ``names``, without those under an environment folder (it has a pyvenv.cfg)."""
    got = set()
    for name in names:
        path = Path(name)
        if path.is_relative_to(repo):
            inside = [p for p in path.parents if p != repo and p.is_relative_to(repo)]
            if not any((p / 'pyvenv.cfg').exists() for p in inside):
                got.add(str(path.relative_to(repo)))
    return got


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jsonl(rows) -> bytes:
    return ''.join(json.dumps(r) + '\n' for r in rows).encode()


def invented():
    """Six train and four dev claims over five invented abstracts."""
    corpus = [{'doc_id': 100 + d, 'title': f'Invented title {d}', 'structured': False,
               'abstract': [f'Lantern number {d}{i} hangs beside door {i}.' for i in range(3 + d % 3)]}
              for d in range(5)]

    def claim(cid, doc, label, sents, more=()):
        ev = {str(doc): [{'sentences': s, 'label': label} for s in sents]} if label else {}
        return {'id': cid, 'claim': f'Lantern number {doc - 100}{sents[0][0] if sents else 9} hangs somewhere.',
                'evidence': ev, 'cited_doc_ids': [doc, *more]}
    train = [claim(1, 100, 'SUPPORT', [[0], [2]]), claim(2, 101, 'SUPPORT', [[1, 2]], (102,)),
             claim(3, 102, 'CONTRADICT', [[0]]), claim(4, 103, None, []), claim(5, 104, 'SUPPORT', [[1], [1, 3]]),
             claim(6, 100, None, [])]
    dev = [claim(11, 101, 'SUPPORT', [[0]]), claim(12, 102, 'SUPPORT', [[3]]), claim(13, 103, 'CONTRADICT', [[1]]),
           claim(14, 104, None, [], (100,))]
    return train, dev, corpus


COUNTS = {'abstracts': 5,
          'train': {'claims': 6, 'pairs': 7, 'SUPPORT': 3, 'CONTRADICT': 1, 'NO_EVIDENCE': 3},
          'dev': {'claims': 4, 'pairs': 5, 'SUPPORT': 2, 'CONTRADICT': 1, 'NO_EVIDENCE': 2}}
N_A, N_B = 12, 3 + 4 + 4 + 4 + 5


def archive(files: dict, extra=(), link=None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for name, data in [*files.items(), *extra]:
            info = tarfile.TarInfo(name)
            if name == link:
                info.type, info.linkname = tarfile.SYMTYPE, '/etc/hostname'
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeOpener:
    def __init__(self, data):
        self.data, self.requests = data, []

    def open(self, req, timeout=None):
        self.requests.append((req.get_method(), req.full_url))
        return contextlib.closing(io.BytesIO(self.data))


class FakeChecker:
    """Logits from shared words; the controls behave, unless told otherwise."""

    def __init__(self, name, log, good=True, tokens=20):
        self.name, self.log, self.good, self.tokens = name, log, good, tokens
        self.id2label = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
        self.fail_after = None

    def lengths(self, premises, claims):
        return [self.tokens] * len(premises)

    def logits(self, premises, claims):
        from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
        from experiments import d112_mv125_factcg_published_format_rescore as mv125
        unrelated = set(mv125.control_pairs()['unrelated']) | {mv115.POLARITY_CONTRADICTED_PAIR}
        out = []
        for p, c in zip(premises, claims):
            self.log.append((self.name, p, c))
            if self.fail_after is not None:
                self.fail_after -= 1
                if self.fail_after < 0:
                    raise KeyboardInterrupt
            good = (p, c) not in unrelated
            if 'Lantern' in p:
                z = 4.0 * len(set(p.split()) & set(c.split())) / len(set(c.split())) - 2.0
            else:
                z = 3.0 if good == self.good else -3.0
            out.append([-z / 2, z / 2] if self.name == 'factcg' else [z / 2, -9.0, -z / 2])
        return np.array(out)


class FakeRuntime:
    def __init__(self, card=CARD, precision='bfloat16_autocast', good=('factcg', 'nli'), tokens=20):
        self.log = []
        self.environment = {'card': card, 'precision': precision, 'torch': 'fake-1', 'transformers': 'fake-1'}
        self.checkers = {n: FakeChecker(n, self.log, n in good, tokens) for n in ('factcg', 'nli')}

    def load(self):
        pass

    def dataset_calls(self):
        return [x for x in self.log if 'Lantern' in x[1]]


def fake_encode(texts):
    vocab = sorted({w for t in texts for w in t.split()})
    return np.array([[float(w in t.split()) for w in vocab] for t in texts], np.float32)


def many(seed=5):
    """90 invented claims over 25 abstracts; some claims have several SUPPORT pairs, and some sentences tie."""
    rng = np.random.default_rng(seed)
    vocab = [f'w{i}' for i in range(30)]
    corpus = [{'doc_id': 500 + d, 'title': 'Invented title', 'structured': False,
               'abstract': [' '.join(['Lantern', *rng.choice(vocab, 5, replace=False)]) + '.'
                            for _ in range(3 + d % 3)]} for d in range(25)]
    claims = []
    for i in range(90):
        docs, evidence, shared = [int(d) for d in rng.choice(25, 1 + i % 3, replace=False)], {}, []
        for d in docs:
            label = ('SUPPORT', 'SUPPORT', 'CONTRADICT', None)[rng.integers(4)]
            if label:
                sents = sorted(int(s) for s in rng.choice(3, 1 + rng.integers(2), replace=False))
                evidence[str(500 + d)] = [{'sentences': sents, 'label': label}]
                shared += corpus[d]['abstract'][sents[0]].strip('.').split()[1:4]
        claims.append({'id': i, 'claim': ' '.join(['Claim', str(i), *shared, *rng.choice(vocab, 2)]),
                       'evidence': evidence, 'cited_doc_ids': [500 + d for d in docs]})
    return claims[:60], claims[60:], corpus


def direct_logits(name, premise, claim) -> list:
    """Three logits of one invented input: noise fixed by the text, and a pull by shared words."""
    noise = np.random.default_rng([ord(ch) for ch in name + premise + claim]).normal(size=3)
    shared = len(set(premise.strip('.').split()) & set(claim.split()))
    z = noise * 2 + [.5 * shared, 0, 0]
    if premise.count('.') > 1:
        z = np.round(z)  # ties among whole abstracts
    return [z[1], z[0]] if name == 'factcg' else [z[0], z[2], z[1]]


def direct_vector(text) -> np.ndarray:
    rng = np.random.default_rng([ord(ch) for ch in text])
    return rng.normal(size=6) * rng.uniform(.1, 9)  # not of length one


def direct_tokens(premise, claim) -> int:
    return 20 * len(premise.split()) + len(claim.split())


class ManyChecker(FakeChecker):
    def lengths(self, premises, claims):
        return [direct_tokens(p, c) for p, c in zip(premises, claims)]

    def logits(self, premises, claims):
        if 'Lantern' not in premises[0]:
            return super().logits(premises, claims)
        return np.array([direct_logits(self.name, p, c) for p, c in zip(premises, claims)])


class ManyRuntime(FakeRuntime):
    def __init__(self):
        super().__init__()
        self.checkers = {n: ManyChecker(n, self.log) for n in ('factcg', 'nli')}


def direct_auc(scores, positive) -> float:
    s, y = np.array(scores), np.array(positive)
    a, b = s[y][:, None], s[~y][None, :]
    return float(((a > b) + .5 * (a == b)).mean()) if y.any() and (~y).any() else NAN


def direct_precision(scores, marked) -> float:
    """The mean over every order of the sentences that keeps higher scores first."""
    each = []
    for order in itertools.permutations(range(len(scores))):
        if all(scores[a] >= scores[b] for a, b in zip(order, order[1:])):
            places = [rank for rank, i in enumerate(order, 1) if i in marked]
            each.append(np.mean([(k + 1) / rank for k, rank in enumerate(places)]))
    return float(np.mean(each))


def direct_interval(figure, pairs, n_claims) -> dict:
    """``figure`` of the list positions of the pairs of every drawn claim, over the frozen draws of claims."""
    of_claim = [[i for i, p in enumerate(pairs) if p['claim_index'] == c] for c in range(n_claims)]
    draws = np.random.default_rng(155002).integers(0, n_claims, (2000, n_claims))
    got = np.array([figure([i for c in row for i in of_claim[c]]) for row in draws], float)
    kept = got[~np.isnan(got)]
    return {'low': float(np.quantile(kept, .025)), 'high': float(np.quantile(kept, .975)),
            'left_out': int(np.isnan(got).sum())}


class Base(unittest.TestCase):
    def setUp(self):
        global pc
        pc = importlib.import_module('experiments.public_checkers')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.out, self.record = self.d / 'scifact', self.d / 'public_checkers.json'
        self.use(*invented())

    def patch(self, name, value):
        p = mock.patch.object(pc, name, value)
        p.start()
        self.addCleanup(p.stop)

    def use(self, train, dev, corpus, counts=COUNTS):
        self.files = {'claims_train.jsonl': jsonl(train), 'claims_dev.jsonl': jsonl(dev),
                      'corpus.jsonl': jsonl(corpus)}
        self.pin(archive({f'data/{k}': v for k, v in self.files.items()},
                         [('data/claims_test.jsonl', b'{}\n')]))
        self.patch('FILES', {k: sha(v) for k, v in self.files.items()})
        self.patch('COUNTS', counts)
        self.patch('REPEATED', {'train': 0, 'dev': 0})
        self.patch('LISTING', ('data/claims_dev.jsonl', 'data/claims_test.jsonl', 'data/claims_train.jsonl',
                               'data/corpus.jsonl'))

    def pin(self, data):
        self.tar = data
        self.patch('ARCHIVE_BYTES', len(data))
        self.patch('ARCHIVE_SHA256', sha(data))

    def fetched(self):
        opener = FakeOpener(self.tar)
        pc.fetch(self.out, opener=opener)
        return opener

    def frozen(self):
        self.fetched()
        models = {}
        for name in pc.MODELS:
            folder = self.d / name
            folder.mkdir()
            (folder / 'weights.bin').write_bytes(name.encode())
            models[name] = {'dir': str(folder), 'sha256': {'weights.bin': sha(name.encode())}}
        self.patch('MODELS', models)
        return pc.freeze(self.out, self.record)

    def scored(self, runtime=None):
        self.frozen()
        self.rt = runtime or FakeRuntime()
        pc.score_checkers(self.out, self.record, load=lambda: self.rt)
        pc.score_similarity(self.out, self.record, encode=fake_encode)

    def refuses(self, pattern, fn, *a, **k):
        with self.assertRaises(SystemExit) as cm:
            fn(*a, **k)
        self.assertRegex(str(cm.exception), pattern)


class Fetch(Base):
    def test_one_get_and_only_the_three_files(self):
        opener = self.fetched()
        self.assertEqual(opener.requests, [('GET', pc.URL)])
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         ['claims_dev.jsonl', 'claims_train.jsonl', 'corpus.jsonl', 'data.tar.gz'])
        for k, v in self.files.items():
            self.assertEqual((self.out / k).read_bytes(), v)

    def test_a_kept_archive_is_unpacked_again_without_a_request(self):
        self.fetched()
        (self.out / 'corpus.jsonl').unlink()
        opener = FakeOpener(b'')
        pc.fetch(self.out, opener=opener)
        self.assertEqual(opener.requests, [])
        self.assertTrue((self.out / 'corpus.jsonl').exists())
        self.refuses('fetched', pc.fetch, self.out, opener=opener)

    def test_wrong_host_or_scheme(self):
        for url in ('https://example.org/release/latest/data.tar.gz', pc.URL.replace('https', 'http'),
                    pc.URL.replace('.com/', '.com.example.org/'), pc.URL.replace('https://', 'https://u@example.org/')):
            with self.subTest(url):
                self.patch('URL', url)
                opener = FakeOpener(self.tar)
                self.refuses('refused', pc.fetch, self.out, opener=opener)
                self.assertEqual(opener.requests, [])

    def test_wrong_size_or_hash_writes_nothing(self):
        for data in (self.tar[:-1], self.tar + b'x', self.tar[:-1] + bytes([self.tar[-1] ^ 1])):
            with self.subTest(len(data)):
                self.refuses('bytes|sha256', pc.fetch, self.out, opener=FakeOpener(data))
                self.assertFalse(self.out.exists() and any(self.out.iterdir()))

    def test_redirect_is_not_followed(self):
        from experiments import public_roles
        handler = [h for h in public_roles.default_opener().handlers if hasattr(h, 'redirect_request')]
        self.assertEqual(len(handler), 1)
        self.refuses('redirect', handler[0].redirect_request, None, None, 302, 'x', {}, 'https://example.org/')
        with mock.patch.object(public_roles, 'default_opener', return_value=FakeOpener(self.tar)) as used:
            pc.fetch(self.out)
        used.assert_called_once_with()

    def test_unexpected_or_unsafe_members(self):
        good = {f'data/{k}': v for k, v in self.files.items()}
        rest = [('data/claims_test.jsonl', b'{}\n')]
        cases = {'unlisted': archive(good, [*rest, ('data/other.jsonl', b'x')]),
                 'missing': archive(good),
                 'parent': archive(good, [*rest, ('data/../../evil', b'x')]),
                 'absolute': archive(good, [*rest, ('/tmp/evil', b'x')]),
                 'twice': archive(good, [*rest, ('data/corpus.jsonl', b'x')]),
                 'link': archive(good, rest, link='data/corpus.jsonl')}
        for name, data in cases.items():
            with self.subTest(name):
                self.pin(data)
                out = self.d / name
                self.refuses('member', pc.fetch, out, opener=FakeOpener(data))
                self.assertFalse((out / 'corpus.jsonl').exists())

    def test_a_used_file_with_another_hash(self):
        self.patch('FILES', {**pc.FILES, 'corpus.jsonl': '0' * 64})
        self.refuses('corpus.jsonl', pc.fetch, self.out, opener=FakeOpener(self.tar))
        self.assertFalse((self.out / 'claims_train.jsonl').exists())


class Count(Base):
    def test_counts_and_inputs(self):
        self.fetched()
        got = pc.count(self.out)
        self.assertEqual(got['counts'], COUNTS)
        self.assertEqual(got['inputs'], {'pairs': N_A, 'support_pairs': 5, 'sentences': N_B})

    def test_refuses_another_hash_and_another_count(self):
        self.fetched()
        self.patch('COUNTS', {**COUNTS, 'dev': {**COUNTS['dev'], 'SUPPORT': 3}})
        self.refuses('counts', pc.count, self.out)
        (self.out / 'corpus.jsonl').write_bytes(self.files['corpus.jsonl'] + b'\n')
        self.refuses('sha256', pc.count, self.out)

    def test_a_pinned_repeat_counts_as_listed_and_any_other_refuses(self):
        train, dev, corpus = invented()
        dev[3]['cited_doc_ids'] = [104, 104]  # the same NO_EVIDENCE abstract twice, as one claim of the dataset has
        self.use(train, dev, corpus)
        self.fetched()
        self.refuses('twice', pc.count, self.out)
        self.patch('REPEATED', {'train': 0, 'dev': 1})
        got = pc.count(self.out)
        self.assertEqual((got['counts'], got['repeated_pairs']), (COUNTS, {'train': 0, 'dev': 1}))
        self.assertEqual(len(pc.inputs_a(pc.load_data(self.out))), N_A)

    def test_the_rows_figures_are_the_pinned_ones(self):
        with mock.patch.dict(sys.modules):
            del sys.modules['experiments.public_checkers']
            real = importlib.import_module('experiments.public_checkers')
        self.assertEqual(real.COUNTS['train'], {'claims': 809, 'pairs': 919, 'SUPPORT': 370, 'CONTRADICT': 194,
                                                'NO_EVIDENCE': 355})
        self.assertEqual(real.COUNTS['dev'], {'claims': 300, 'pairs': 340, 'SUPPORT': 138, 'CONTRADICT': 71,
                                              'NO_EVIDENCE': 131})
        self.assertEqual((real.COUNTS['abstracts'], real.REPEATED, real.ARCHIVE_BYTES),
                         (5183, {'train': 0, 'dev': 1}, 3115079))
        self.assertEqual(len(real.LISTING), 17)

    def test_refuses_data_that_breaks_the_pair_definition(self):
        def broken(change):
            train, dev, corpus = invented()
            change(train, corpus)
            return train, dev, corpus
        cases = {
            'not cited': lambda t, c: t[0].update(cited_doc_ids=[101]),
            'twice': lambda t, c: t[0].update(cited_doc_ids=[100, 100]),
            'corpus': lambda t, c: t[3].update(cited_doc_ids=[999]),
            'label': lambda t, c: t[0]['evidence']['100'][1].update(label='CONTRADICT'),
            'sentence': lambda t, c: t[0]['evidence']['100'][0].update(sentences=[7]),
            'marked': lambda t, c: t[0]['evidence']['100'].clear(),
            'blank': lambda t, c: c[0]['abstract'].__setitem__(0, '  '),
            'claim id': lambda t, c: t[1].update(id=1),
        }
        for i, (word, change) in enumerate(cases.items()):
            with self.subTest(word):
                self.use(*broken(change))
                self.out = self.d / f'case{i}'
                self.fetched()
                self.refuses(word, pc.count, self.out)


class Inputs(Base):
    def test_premise_marked_sentences_and_order(self):
        self.fetched()
        data = pc.load_data(self.out)
        first = data['pairs'][0]
        self.assertEqual((first['claim_index'], first['split'], first['label']), (0, 'train', 'SUPPORT'))
        self.assertEqual(first['marked'], [0, 2])  # two rationales, united
        self.assertEqual([p['marked'] for p in data['pairs'] if p['claim_id'] == 5], [[1, 3]])
        self.assertEqual([p['label'] for p in data['pairs'] if p['claim_id'] == 2], ['SUPPORT', 'NO_EVIDENCE'])
        a, b = pc.inputs_a(data), pc.inputs_b(data)
        self.assertEqual((len(a), len(b)), (N_A, N_B))
        self.assertEqual(a[0][0], 'Lantern number 00 hangs beside door 0. Lantern number 01 hangs beside door 1. '
                                  'Lantern number 02 hangs beside door 2.')
        self.assertEqual(b[1], ('Lantern number 01 hangs beside door 1.', 'Lantern number 00 hangs somewhere.'))

    def test_whitespace_at_the_ends_is_stripped_and_the_title_is_not_used(self):
        self.assertEqual(pc.premise_of([' One. ', 'Two.\n']), 'One. Two.')
        self.fetched()
        self.assertFalse(any('title' in p for p, _ in pc.inputs_a(pc.load_data(self.out))))


class Figures(Base):
    def test_average_precision_hand_worked(self):
        self.assertAlmostEqual(pc.average_precision([.9, .8, .7, .6], [0, 2]), (1 + 2 / 3) / 2, places=15)
        self.assertAlmostEqual(pc.average_precision([.1, .2, .3], [0]), 1 / 3, places=15)
        self.assertEqual(pc.average_precision([.1, .2], [0, 1]), 1.0)
        self.assertAlmostEqual(pc.average_precision([1, 1, 0], [0]), (1 + 1 / 2) / 2, places=15)

    def test_ties_are_the_mean_over_every_order(self):
        for scores, marked in (([2, 1, 1, 1, 0], [1, 4]), ([1, 1, 1, 1], [0, 3]), ([3, 3, 1, 1, 1], [0, 2, 3])):
            each = []
            for order in itertools.permutations(range(len(scores))):
                if all(scores[a] >= scores[b] for a, b in zip(order, order[1:])):
                    hits, total = 0, 0.0
                    for rank, i in enumerate(order, 1):
                        if i in marked:
                            hits += 1
                            total += hits / rank
                    each.append(total / len(marked))
            self.assertAlmostEqual(pc.average_precision(scores, marked), float(np.mean(each)), places=12)
        self.assertAlmostEqual(pc.random_precision(4, 2), pc.average_precision([7] * 4, [0, 3]), places=15)

    def test_auc_with_ties_and_weights(self):
        s, y = [3, 1, 2, 1], [True, True, False, False]
        self.assertAlmostEqual(pc.roc_auc(s, y), (1 + 1 + 0 + .5) / 4, places=15)
        self.assertAlmostEqual(pc.roc_auc(s, y, [2, 0, 1, 1]), 1.0, places=15)
        self.assertAlmostEqual(pc.roc_auc(s, y, [2, 1, 3, 1]),
                               pc.roc_auc([3, 3, 1, 2, 2, 2, 1], [1, 1, 1, 0, 0, 0, 0]), places=15)
        self.assertIsNone(pc.roc_auc(s, y, [0, 0, 1, 1]))

    def test_word_overlap(self):
        self.assertEqual(pc.word_overlap('The red Lamp, the lamp!', 'A lamp is RED.'), 2 / 3)
        self.assertEqual(pc.word_overlap('Alpha', 'beta'), 0.0)
        self.assertEqual(pc.word_overlap('...', 'beta'), 0.0)

    def test_cutoff_from_train_applied_to_dev(self):
        cut = pc.best_cutoff([.1, .4, .35, .8], [False, False, True, True])
        self.assertEqual(cut, .35)  # .35 and .8 both give 0.75; the lowest is taken
        self.assertEqual(pc.balanced_accuracy([.1, .4, .35, .8], [False, False, True, True], cut), .75)
        self.assertEqual(pc.balanced_accuracy([.35, .2, .9], [True, True, False], cut), .25)
        self.assertEqual(pc.best_cutoff([1, 2, 3, 4], [False, False, True, True]), 3)

    def test_draws_are_whole_claims_and_shared(self):
        w = pc.draw_weights(7)
        self.assertEqual(w.shape, (2000, 7))
        self.assertTrue((w.sum(1) == 7).all())
        np.testing.assert_array_equal(w, pc.draw_weights(7))
        idx = np.random.default_rng(pc.BOOT_SEED).integers(0, 7, (2000, 7))
        np.testing.assert_array_equal(w[3], np.bincount(idx[3], minlength=7))
        claims = [0, 0, 1, 2]
        mean = pc.draw_means([1., 3., 5., 0.], claims, w[:, :3])
        num, den = w[:, 0] * 4 + w[:, 1] * 5, 2 * w[:, 0] + w[:, 1] + w[:, 2]
        np.testing.assert_array_equal(np.isnan(mean), den == 0)
        np.testing.assert_allclose(mean[den > 0], num[den > 0] / den[den > 0], rtol=1e-12)
        self.assertEqual(pc.interval([1.0] * 5 + [NAN]), {'low': 1.0, 'high': 1.0, 'left_out': 1})

    def test_an_arm_against_itself_has_a_zero_interval(self):
        w = pc.draw_weights(4)
        a = pc.draw_means([.2, .4, .9, .1], [0, 1, 2, 3], w)
        self.assertEqual(pc.interval(a - a), {'low': 0.0, 'high': 0.0, 'left_out': 0})


class Readings(Base):
    def test_part_a_at_and_around_the_bars(self):
        sep, no, nd = pc.READ_A
        e = 1e-12
        for auc, low, want in ((.80, .75, sep), (.80 - e, .79, nd), (.80, .75 - e, nd), (.99, .9, sep),
                               (.70, .6, nd), (.70 - e, .6, no), (0., 0., no), (1., 1., sep), (.75, .72, nd),
                               (None, None, nd), (NAN, .8, nd), (.9, NAN, nd), (.9, None, nd), (INF, .8, nd),
                               (True, True, nd)):
            with self.subTest((auc, low)):
                self.assertEqual(pc.reading_a(auc, low), want)

    def test_part_b_at_and_around_the_bars(self):
        better, no, nd = pc.READ_B
        e = 1e-12
        for diff, low, want in ((.05, e, better), (.05, 0., nd), (.05 - e, .01, nd), (.3, -.01, nd), (.02, .01, nd),
                                (.02 - e, .01, no), (-.4, -.5, no), (0., -.1, no), (None, None, nd), (NAN, 1., nd),
                                (.1, None, nd), (.1, INF, nd), (-INF, 0., nd), (True, True, nd)):
            with self.subTest((diff, low)):
                self.assertEqual(pc.reading_b(diff, low), want)

    def test_every_pair_of_readings_has_one_consequence(self):
        got = {(a, b): pc.consequence(a, b) for a in pc.READ_A for b in pc.READ_B}
        self.assertEqual(set(got.values()), set(pc.CONSEQUENCES))
        fails, both, closes_nothing = pc.CONSEQUENCES
        for (a, b), c in got.items():
            failed = a == pc.READ_A[1] or b == pc.READ_B[1]
            passed = a == pc.READ_A[0] and b == pc.READ_B[0]
            self.assertEqual(c, fails if failed else both if passed else closes_nothing)
        self.refuses('reading', pc.consequence, 'x', pc.READ_B[0])

    def test_the_rival_is_the_better_one_and_a_tie_is_bge_m3(self):
        self.assertEqual(pc.better_rival({'bge_m3': .4, 'word_overlap': .5}), 'word_overlap')
        self.assertEqual(pc.better_rival({'bge_m3': .5, 'word_overlap': .5}), 'bge_m3')

    def test_the_bars_are_those_of_the_row(self):
        self.assertEqual(pc.BARS, {'auc_pass': .80, 'auc_low': .75, 'auc_fail': .70, 'map_pass': .05, 'map_fail': .02})
        self.assertEqual(pc.DRAWS, 2000)


class Freeze(Base):
    def test_freeze_verify_and_record(self):
        f = self.frozen()
        got = pc.verify_freeze(self.out, self.record)
        self.assertTrue(got['ok'])
        rec = json.loads(self.record.read_text())
        self.assertEqual((rec['status'], rec['freeze_sha256']),
                         ('frozen', sha((self.out / 'freeze.json').read_bytes())))
        self.assertEqual({k: v for k, v in rec.items() if k not in ('status', 'freeze_sha256')}, f)
        self.assertEqual(f['inputs'], {'pairs': N_A, 'support_pairs': 5, 'sentences': N_B})
        self.assertEqual(f['dataset_scores_made'], 0)
        for text in ('Lantern', 'Invented title'):
            self.assertNotIn(text, self.record.read_text())

    def test_one_changed_byte_in_any_pinned_file_refuses(self):
        self.frozen()
        pinned = [self.out / n for n in (*pc.FILES, 'data.tar.gz', 'freeze.json')]
        pinned += [Path(m['dir']) / 'weights.bin' for m in pc.MODELS.values()]
        for path in [*pinned, self.record]:
            with self.subTest(path.name):
                raw = path.read_bytes()
                path.write_bytes(raw[:-2] + bytes([raw[-2] ^ 1]) + raw[-1:])
                with self.assertRaises((SystemExit, ValueError)):
                    pc.verify_freeze(self.out, self.record)
                path.write_bytes(raw)
        self.assertTrue(pc.verify_freeze(self.out, self.record)['ok'])

    def test_a_changed_code_file_refuses(self):
        self.frozen()
        real = pc.code_hashes()
        self.assertIn('experiments/public_checkers.py', real)
        for name in real:
            with mock.patch.object(pc, 'code_hashes', return_value={**real, name: '0' * 64}):
                self.refuses('code', pc.verify_freeze, self.out, self.record)

    def test_a_changed_rule_refuses(self):
        self.frozen()
        with mock.patch.object(pc, 'BOOT_SEED', 1):
            self.refuses('boot_seed|seed|field', pc.verify_freeze, self.out, self.record)

    def test_unknown_files_and_step_2_outputs(self):
        self.frozen()
        (self.out / 'results.json').write_text('{}')
        self.refuses('step 2', pc.verify_freeze, self.out, self.record)
        self.assertTrue(pc.verify_freeze(self.out, self.record, allow_step2=True)['ok'])
        self.refuses('step 2', pc.freeze, self.out, self.record)
        (self.out / 'results.json').unlink()
        (self.out / 'tmpabc.tmp').write_text('{')  # left by a run killed while it wrote
        self.assertTrue(pc.verify_freeze(self.out, self.record, allow_step2=True)['ok'])
        (self.out / 'stray.txt').write_text('x')
        self.refuses('unknown', pc.verify_freeze, self.out, self.record, allow_step2=True)

    def test_step_2_commands(self):
        f = self.frozen()
        claim = re.compile(r'^[a-z0-9.#:+-]+$')
        self.assertEqual(list(f['step2_commands']), ['verify_freeze', 'score_checkers', 'score_similarity', 'evaluate'])
        for name, cmd in f['step2_commands'].items():
            argv = shlex.split(cmd)
            claims = [argv[i + 1] for i, a in enumerate(argv) if a == '-c']
            self.assertTrue(claims and all(claim.match(c) for c in claims), cmd)
            cpu = [c.split(':')[1] for c in claims if c.startswith('cpu:')][0]
            for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                self.assertIn(f'{var}={cpu}', argv)
            self.assertTrue(argv[argv.index('-n') + 1].startswith('embed-write BM-02'))
            self.assertEqual('gpu.3090:1' in claims, name == 'score_checkers')


class Score(Base):
    def test_refuses_without_a_matching_record(self):
        self.frozen()
        good = self.record.read_text()
        calls = (lambda: pc.score_checkers(self.out, self.record, load=self.fail),
                 lambda: pc.score_similarity(self.out, self.record, encode=self.fail),
                 lambda: pc.evaluate(self.out, self.record))
        rec = json.loads(good)
        for text in (None, json.dumps({**rec, 'freeze_sha256': '0' * 64}), json.dumps({**rec, 'status': 'draft'}),
                     json.dumps({**rec, 'row': 'BM-01'})):
            self.record.unlink() if text is None else self.record.write_text(text)
            for call in calls:
                self.refuses('record', call)
            self.record.write_text(good)
        with mock.patch.object(pc, 'code_hashes', return_value={}):
            for call in calls:
                self.refuses('code', call)

    def test_needs_an_rtx_3090_in_bfloat16(self):
        self.frozen()
        for kw in ({'card': None}, {'card': 'NVIDIA RTX A2000 12GB'}, {'precision': 'float16_autocast'}):
            rt = FakeRuntime(**kw)
            self.refuses('RTX 3090', pc.score_checkers, self.out, self.record, load=lambda: rt)
            self.assertEqual(rt.log, [])

    def test_a_failed_control_of_either_checker_stops_before_the_data(self):
        self.frozen()
        for good in (('factcg',), ('nli',)):
            rt = FakeRuntime(good=good)
            with mock.patch.object(pc, 'inputs_a', side_effect=AssertionError('dataset text prepared')):
                self.refuses('control|polarity', pc.score_checkers, self.out, self.record, load=lambda: rt)
            self.assertEqual(rt.dataset_calls(), [])
            self.assertFalse((self.out / 'scores_checkers.json').exists())

    def test_a_prompt_over_2048_tokens_refuses_before_any_score(self):
        self.frozen()
        rt = FakeRuntime()
        rt.checkers['factcg'].tokens = 2049
        self.refuses('2048', pc.score_checkers, self.out, self.record, load=lambda: rt)
        self.assertEqual(rt.dataset_calls(), [])

    def test_long_nli_inputs_are_counted_not_refused(self):
        rt = FakeRuntime()
        rt.checkers['nli'].tokens = 600
        self.scored(rt)
        got = json.loads((self.out / 'scores_checkers.json').read_text())['lengths']
        self.assertEqual(got['nli']['A'], {'inputs': N_A, 'max_tokens': 600, 'over_512': N_A, 'truncated': N_A})
        self.assertEqual(got['factcg']['B'], {'inputs': N_B, 'max_tokens': 20, 'over_512': 0, 'truncated': 0})

    def test_continues_after_an_interruption_without_scoring_twice(self):
        self.patch('BLOCK', 4)
        self.frozen()
        rt = FakeRuntime()
        rt.checkers['nli'].fail_after = 2 + 9  # 2 control pairs, then inside the third block of part A
        with self.assertRaises(KeyboardInterrupt):
            pc.score_checkers(self.out, self.record, load=lambda: rt)
        self.assertFalse((self.out / 'scores_checkers.json').exists())
        again = FakeRuntime()
        pc.score_checkers(self.out, self.record, load=lambda: again)
        self.assertEqual(len(again.dataset_calls()), (N_A - 8) + N_B)
        whole = json.loads((self.out / 'scores_checkers.json').read_text())
        other = self.d / 'other'
        self.out, self.record = other, self.d / 'other.json'
        pc.fetch(other, opener=FakeOpener(self.tar))
        pc.freeze(other, self.record)
        pc.score_checkers(other, self.record, load=FakeRuntime)
        self.assertEqual(whole['scores'], json.loads((other / 'scores_checkers.json').read_text())['scores'])

    def test_never_mixes_two_runs(self):
        self.patch('BLOCK', 4)
        self.frozen()

        def interrupted():
            rt = FakeRuntime()
            rt.checkers['nli'].fail_after = 2 + 5
            with self.assertRaises(KeyboardInterrupt):
                pc.score_checkers(self.out, self.record, load=lambda: rt)
        interrupted()
        changed = FakeRuntime()
        changed.environment['torch'] = 'fake-2'
        self.refuses('another run|environment', pc.score_checkers, self.out, self.record, load=lambda: changed)
        self.assertEqual(changed.dataset_calls(), [])
        block = sorted((self.out / 'blocks').glob('*.json'))[0]
        body = json.loads(block.read_text())
        block.write_text(json.dumps({**body, 'run_id': 'other'}))
        self.refuses('another run', pc.score_checkers, self.out, self.record, load=FakeRuntime)

    def test_a_second_process_and_a_finished_run_are_refused(self):
        self.frozen()
        with pc.run_lock(self.out):
            self.refuses('running', pc.score_checkers, self.out, self.record, load=FakeRuntime)
        pc.score_checkers(self.out, self.record, load=FakeRuntime)
        self.refuses('already', pc.score_checkers, self.out, self.record, load=FakeRuntime)
        pc.score_similarity(self.out, self.record, encode=fake_encode)
        self.refuses('already', pc.score_similarity, self.out, self.record, encode=fake_encode)

    def test_non_finite_logits_refuse(self):
        self.frozen()
        rt = FakeRuntime()
        real = rt.checkers['nli'].logits
        rt.checkers['nli'].logits = lambda p, c: real(p, c) * (NAN if 'Lantern' in p[0] else 1)
        self.refuses('finite', pc.score_checkers, self.out, self.record, load=lambda: rt)

    def test_scoring_runs_with_remote_sockets_denied(self):
        import socket
        from service.network_guard import NetworkGuardError
        self.frozen()

        def load():
            with self.assertRaises(NetworkGuardError):
                socket.create_connection(('192.0.2.1', 443), timeout=1)
            return FakeRuntime()
        pc.score_checkers(self.out, self.record, load=load)


class Calls(Base):
    """The tokenizer calls, on a tokenizer that records them."""

    class Tok:
        eos_token, pad_token = '[SEP]', '[PAD]'

        def __init__(self):
            self.calls = []

        def __call__(self, *a, **k):
            self.calls.append((a, k))
            return {'input_ids': [[1, 2, 3]] * len(a[0])}

    def test_factcg_in_the_published_format(self):
        from experiments import d112_mv125_factcg_published_format_rescore as mv125
        tok = self.Tok()
        pc.encode_factcg(tok, ['P.'], ['C.'])
        (texts,), kw = tok.calls[0]
        self.assertEqual(texts, [mv125.build_prompt('P.', 'C.', mv125.PRIMARY_CALL)])
        self.assertEqual(kw, {'max_length': 2048, 'truncation': 'only_first', 'padding': 'longest',
                              'return_tensors': 'pt'})

    def test_nli_pair_call_truncates_the_premise_only(self):
        tok = self.Tok()
        pc.encode_nli(tok, ['P.'], ['C.'])
        args, kw = tok.calls[0]
        self.assertEqual(args, (['P.'], ['C.']))
        self.assertEqual(kw, {'max_length': 512, 'truncation': 'only_first', 'padding': True, 'return_tensors': 'pt'})


class Evaluate(Base):
    def test_full_pass_on_invented_pairs(self):
        self.scored()
        got = pc.evaluate(self.out, self.record)
        self.assertEqual(got, json.loads((self.out / 'results.json').read_text()))
        for name in ('factcg', 'nli'):
            c = got['checkers'][name]
            self.assertIn(c['part_a']['reading'], pc.READ_A)
            self.assertIn(c['part_b']['reading'], pc.READ_B)
            self.assertEqual(c['consequence'], pc.consequence(c['part_a']['reading'], c['part_b']['reading']))
            self.assertEqual(c['part_a']['pairs'], N_A)
            for k in ('support_against_contradict', 'support_against_no_evidence', 'train', 'dev', 'cutoff'):
                self.assertIn(k, c['part_a']['beside'])
            self.assertIn('interval_includes_0', c['part_b']['against_random'])
        self.assertEqual(set(got['rivals']), {'bge_m3', 'word_overlap', 'random'})
        self.assertEqual(got['checkers']['nli']['part_b']['map'], got['rivals']['word_overlap']['map'])
        self.refuses('already', pc.evaluate, self.out, self.record)

    def test_figures_equal_a_direct_computation(self):
        self.scored()
        got = pc.evaluate(self.out, self.record)
        data = pc.load_data(self.out)
        scores = json.loads((self.out / 'scores_checkers.json').read_text())['scores']['factcg']
        y = [p['label'] == 'SUPPORT' for p in data['pairs']]
        pos = [s for s, t in zip(scores['A'], y) if t]
        neg = [s for s, t in zip(scores['A'], y) if not t]
        auc = np.mean([(a > b) + .5 * (a == b) for a in pos for b in neg])
        self.assertAlmostEqual(got['checkers']['factcg']['part_a']['auc'], auc, places=14)
        aps, at = [], 0
        for p in data['pairs']:
            if p['label'] == 'SUPPORT':
                n = len(p['sentences'])
                aps.append(pc.average_precision(scores['B'][at:at + n], p['marked']))
                at += n
        self.assertAlmostEqual(got['checkers']['factcg']['part_b']['map'], float(np.mean(aps)), places=14)

    def assertSame(self, got, want, at='results'):
        if isinstance(want, dict):
            self.assertEqual(set(got), set(want), at)
            for k in want:
                self.assertSame(got[k], want[k], f'{at}.{k}')
        elif isinstance(want, float):
            self.assertAlmostEqual(got, want, places=10, msg=at)
        else:
            self.assertEqual(got, want, at)

    def test_the_whole_results_file_equals_a_direct_computation(self):
        train, dev, corpus = many()
        counts = {'abstracts': len(corpus)}
        for split, claims in (('train', train), ('dev', dev)):
            labels = [c['evidence'].get(str(d), [{'label': 'NO_EVIDENCE'}])[0]['label']
                      for c in claims for d in c['cited_doc_ids']]
            counts[split] = {'claims': len(claims), 'pairs': len(labels),
                             **{x: labels.count(x) for x in ('SUPPORT', 'CONTRADICT', 'NO_EVIDENCE')}}
        self.use(train, dev, corpus, counts)
        words = mock.patch.object(pc.mv125, 'AUTHORS_CHUNK_WORD_TOKENS', 25)
        words.start()
        self.addCleanup(words.stop)
        self.frozen()
        pc.score_checkers(self.out, self.record, load=ManyRuntime)
        pc.score_similarity(self.out, self.record, encode=lambda texts: np.stack([direct_vector(t) for t in texts]))
        pc.evaluate(self.out, self.record)
        got = json.loads((self.out / 'results.json').read_text())

        text = {a['doc_id']: a['abstract'] for a in corpus}
        pairs = []
        for index, c in enumerate([*train, *dev]):
            for d in c['cited_doc_ids']:
                ev = c['evidence'].get(str(d))
                pairs.append({'claim_index': index, 'split': 'train' if index < len(train) else 'dev',
                              'claim': c['claim'], 'sentences': text[d], 'marked': ev[0]['sentences'] if ev else [],
                              'label': ev[0]['label'] if ev else 'NO_EVIDENCE'})
        n, support = len(train) + len(dev), [p for p in pairs if p['label'] == 'SUPPORT']
        self.assertLess(len({p['claim_index'] for p in support}), len(support))  # draws by pair are another figure

        def score(name, premise, claim):
            z = direct_logits(name, premise, claim)
            return float(z[1] - z[0]) if name == 'factcg' else float(z[0] - z[2])

        def cosine(s, c):
            a, b = direct_vector(s), direct_vector(c)
            return float(a @ b / math.sqrt((a @ a) * (b @ b)))

        def overlap(s, c):
            a, b = set(s.lower().strip('.').split()), set(c.lower().split())
            return len(a & b) / len(b)
        rank = {'factcg': lambda s, c: score('factcg', s, c), 'nli': lambda s, c: score('nli', s, c),
                'bge_m3': cosine, 'word_overlap': overlap, 'random': lambda s, c: 0.0}
        ap = {k: [direct_precision([f(s, p['claim']) for s in p['sentences']], p['marked']) for p in support]
              for k, f in rank.items()}

        def mean(values, keep=lambda p: True):
            return float(np.mean([v for v, p in zip(values, support) if keep(p)]))

        def spread(values):
            return direct_interval(lambda at: np.mean([values[i] for i in at]) if at else NAN, support, n)

        def by_split(k):
            return {s: mean(ap[k], lambda p: p['split'] == s) for s in ('train', 'dev')}
        rival = 'word_overlap' if mean(ap['word_overlap']) > mean(ap['bge_m3']) else 'bge_m3'

        def minus(k, other):
            return {'difference': mean(ap[k]) - mean(ap[other]),
                    'interval': spread([a - b for a, b in zip(ap[k], ap[other])])}

        def balanced(scores, y, cut):
            hit = [s >= cut for s, t in zip(scores, y) if t]
            miss = [s < cut for s, t in zip(scores, y) if not t]
            return (sum(hit) / len(hit) + sum(miss) / len(miss)) / 2

        inputs = {'A': [(' '.join(p['sentences']), p['claim']) for p in pairs],
                  'B': [(s, p['claim']) for p in support for s in p['sentences']]}
        tokens = {k: [direct_tokens(*x) for x in v] for k, v in inputs.items()}
        self.assertTrue(0 < sum(x > 512 for x in tokens['A']) < len(pairs))
        want = {'row': 'BM-02', 'freeze_sha256': sha((self.out / 'freeze.json').read_bytes()), 'run_id': got['run_id'],
                'basis': got['basis'], 'claims': n, 'draws': 2000, 'boot_seed': 155002, 'better_rival': rival,
                'rivals': {k: {'map': mean(ap[k]), 'interval': spread(ap[k]), 'by_split': by_split(k)}
                           for k in ('bge_m3', 'word_overlap', 'random')},
                'lengths': {k: {part: {'inputs': len(v), 'max_tokens': max(v), 'over_512': sum(x > 512 for x in v),
                                       'truncated': sum(x > (2048 if k == 'factcg' else 512) for x in v)}
                                for part, v in tokens.items()} for k in ('factcg', 'nli')},
                'premises_over_550_words': sum(len(p.split()) > 25 for p, _ in inputs['A']), 'checkers': {}}
        told_apart = {'cut-off': False, 'reading': False}
        for k in ('factcg', 'nli'):
            s, y = [score(k, *x) for x in inputs['A']], [p['label'] == 'SUPPORT' for p in pairs]

            def auc(keep, s=s, y=y):
                at = [i for i, p in enumerate(pairs) if keep(p)]
                kept = [pairs[i] for i in at]
                return {'auc': direct_auc([s[i] for i in at], [y[i] for i in at]), 'pairs': len(at),
                        'interval': direct_interval(lambda d: direct_auc([s[at[i]] for i in d], [y[at[i]] for i in d])
                                                    if d else NAN, kept, n)}
            by = {x: [(a, b) for a, b, p in zip(s, y, pairs) if p['split'] == x] for x in ('train', 'dev')}

            def cut_of(x):
                return max(sorted({a for a, _ in by[x]}), key=lambda c: balanced(*zip(*by[x]), c))
            cut = cut_of('train')
            main, best, chance = auc(lambda p: True), minus(k, rival), minus(k, 'random')
            low, high = chance['interval']['low'], chance['interval']['high']
            told_apart['cut-off'] |= cut != cut_of('dev')
            told_apart['reading'] |= (pc.reading_b(best['difference'], best['interval']['low'])
                                      != pc.reading_b(chance['difference'], low))
            a = {**main, 'reading': pc.reading_a(main['auc'], main['interval']['low']), 'beside': {
                'support_against_contradict': auc(lambda p: p['label'] != 'NO_EVIDENCE'),
                'support_against_no_evidence': auc(lambda p: p['label'] != 'CONTRADICT'),
                'train': auc(lambda p: p['split'] == 'train'), 'dev': auc(lambda p: p['split'] == 'dev'),
                'cutoff': {'from_train': cut, 'balanced_accuracy_train': balanced(*zip(*by['train']), cut),
                           'balanced_accuracy_dev': balanced(*zip(*by['dev']), cut)}}}
            b = {'map': mean(ap[k]), 'interval': spread(ap[k]), 'pairs': len(support),
                 'against_better_rival': {'rival': rival, **best},
                 'reading': pc.reading_b(best['difference'], best['interval']['low']),
                 'against_random': {**chance, 'interval_includes_0': low <= 0 <= high},
                 'beside': {'against_each_rival': {r: minus(k, r) for r in ('bge_m3', 'word_overlap')},
                            'by_split': by_split(k)}}
            want['checkers'][k] = {'part_a': a, 'part_b': b, 'consequence': pc.consequence(a['reading'], b['reading'])}
        self.assertEqual(told_apart, {'cut-off': True, 'reading': True})  # else a wrong source would go unseen
        self.assertSame(got, want)

    def test_needs_both_parts_and_whole_finite_scores(self):
        self.frozen()
        pc.score_checkers(self.out, self.record, load=FakeRuntime)
        self.refuses('similarity', pc.evaluate, self.out, self.record)
        pc.score_similarity(self.out, self.record, encode=fake_encode)
        path = self.out / 'scores_checkers.json'
        good = json.loads(path.read_text())
        for change in (lambda s: s['scores']['nli']['A'].pop(), lambda s: s['scores']['nli']['B'].__setitem__(0, None),
                       lambda s: s.update(freeze_sha256='0' * 64), lambda s: s['scores'].pop('factcg')):
            bad = json.loads(json.dumps(good))
            change(bad)
            path.write_text(json.dumps(bad))
            self.refuses('scores', pc.evaluate, self.out, self.record)
        self.assertFalse((self.out / 'results.json').exists())

    def test_every_repository_file_that_runs_is_pinned(self):
        self.frozen()
        seen = set()

        def trace(frame, event, arg):
            if event == 'call' and frame.f_code.co_name != '<module>':
                seen.add(frame.f_code.co_filename)
        sys.setprofile(trace)
        try:
            pc.score_checkers(self.out, self.record, load=FakeRuntime)
            pc.score_similarity(self.out, self.record, encode=fake_encode)
            pc.evaluate(self.out, self.record)
        finally:
            sys.setprofile(None)
        ran = {f for f in repository_files(seen) if not f.startswith('tests/')}
        self.assertIn('experiments/public_checkers.py', ran)
        self.assertEqual(ran - set(pc.code_hashes()), set())

    def test_files_of_an_environment_inside_the_checkout_are_not_the_repositorys(self):
        repo = self.d / 'checkout'
        for folder in ('.venv', 'tools/env'):
            (repo / folder).mkdir(parents=True)
            (repo / folder / 'pyvenv.cfg').write_text('')
        names = ['service/vectors.py', '.venv/lib/python3/site-packages/numpy/core.py', 'tools/env/lib/x.py',
                 'tools/own.py', 'venv_like/own.py']
        others = [str(self.d / 'checkout-2' / 'x.py'), '<string>']
        self.assertEqual(repository_files([*(str(repo / n) for n in names), *others], repo),
                         {'service/vectors.py', 'tools/own.py', 'venv_like/own.py'})


class Import(Base):
    def test_importing_opens_no_private_file(self):
        code = ("import sys; seen=[]\n"
                "sys.addaudithook(lambda e,a: seen.append(str(a[0])) if e=='open' else None)\n"
                "import experiments.public_checkers\n"
                "bad=[p for p in seen if not p.endswith(('.py','.pyc','.so')) and 'embed-write/output' in p]\n"
                "print(len(bad)); print('torch' in sys.modules)")
        got = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True,
                             env={**os.environ, 'PYTHONPATH': str(REPO), 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(got.stdout.split(), ['0', 'False'])


if __name__ == '__main__':
    unittest.main()
