"""BM-07 (R313/A617): four ways to give BGE-M3 a sentence, on invented abstracts and stand-in encoders only."""
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from experiments import public_context as pc
from experiments import public_encoders as pe
from experiments import public_roles as pr
from experiments import public_roles_fit
from experiments.arms import contextual_prefix, late_chunking
from service.vectors import Level
from tests.test_public_checkers import repository_files
from tests.test_public_encoders import Tensor, newton

ROLES = ['background', 'objective', 'method', 'result', 'other']
WORDS = {'background': 'lamps were often yellow', 'objective': 'we ask whether lamps matter',
         'method': 'forty people read pages', 'result': 'reading was faster', 'other': 'the plan is online'}
BETTER, NO_BETTER, UNDECIDED = ('better than the sentence alone', 'no better than the sentence alone', 'not decided')
UNCONVERGED = 'not decided: the fit did not converge'
CONTRASTS = ('P minus S', 'L minus S', 'L minus M', 'M minus S')
MERGED = dict(merged=lambda record: True)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rng(*what):
    return np.random.default_rng(int(digest(' '.join(map(str, what)).encode())[:8], 16))


def of_dataset(text):
    return any(f' {s} ' in text for s in pr.SPLITS)


def invented_meaning(text, dims=12):
    """Points to the topic of the invented triples whose words the text has."""
    v = np.zeros(dims)
    words = set(text.split())
    for i, (one, same, other) in enumerate(pe.INVENTED):
        v[i] = 2 * len(words & (set(one.split()) ^ set(same.split()) | set(one.split()) & set(same.split())))
        v[dims - 1 - i] = 3 * len(words & (set(other.split()) - set(one.split()) - set(same.split())))
    return v + rng('meaning', text).normal(size=dims) * 0.02


class FakeEncoder:
    """Vectors that carry the role with a strength for each arm; an input's context shifts them in P and L."""
    strengths = {'S': 0.4, 'P': 4.0, 'L': 0.4, 'M': 0.4}
    noise = 0.3

    def __init__(self, environment=None, fail_after=None, broken=None, drift=0.5, strengths=None):
        self.environment = environment or {'device': pe.CARD, 'number_format': 'float32', 'cuda': '13.0',
                                           'versions': pe.VERSIONS['gpu']}
        self.fail_after, self.broken, self.drift = fail_after, broken, drift
        self.strengths = strengths or self.strengths
        self.seen = []

    def encode(self, arm, items):
        self.seen.append((arm, list(items)))
        dataset = any(of_dataset(i.text) for i in items)
        if self.fail_after is not None and dataset:
            if self.fail_after == 0:
                raise RuntimeError('power cut')
            self.fail_after -= 1
        V = []
        for item in items:
            if arm == 'P':
                before, _, text = item.text.rpartition('\n\n')
                V.append(self.one(arm, text, before))
            else:
                V += [self.one(arm, item.text[a:b], item.text[:a] + item.text[b:] if arm == 'L' else '')
                      for a, b in item.spans]
        V = np.stack(V)
        if self.broken == ('batch', arm) and len(items) > 1:
            V[-1, 1] += self.drift
        if self.broken == ('nan', arm) and dataset:
            V[0, 0] = np.nan
        if self.broken == ('zero', arm) and dataset:
            V[-1] = 0
        if self.broken == ('short', arm) and dataset:
            V = V[:-1]
        return V.astype(np.float32), 0

    def one(self, arm, text, context):
        kind = {'P': 'first', 'S': 'first', 'L': 'mean', 'M': 'mean'}[arm]  # without context P is S, and L is M
        if of_dataset(text):
            v = 1 + rng(kind, text).normal(size=12) * self.noise
            v[[text.startswith(w) for w in WORDS.values()].index(True)] += self.strengths[arm]
        else:
            v = invented_meaning(text)
            v = v / np.linalg.norm(v) + rng(kind).normal(size=12) * 0.01
            if self.broken == ('meaning', arm) and text == pe.INVENTED[2][1]:
                v = -v
        if self.broken == ('onnx', arm):
            v = v + self.drift * rng('drift').normal(size=12)
        deaf = {'deaf': True, 'deaf to the first context': context.strip() == pc.CONTEXTS[0],
                'deaf in one sentence': text == pe.INVENTED[3][1]}
        if context and not (self.broken and self.broken[1] == arm and deaf.get(self.broken[0])):
            same = self.broken == ('one context for all', arm)
            v = v + rng('context', '' if same else context).normal(size=12) * 0.05
        return v


class WeakEncoder(FakeEncoder):
    """Roles only partly in the vector; every abstract shifts its sentences, and no two vectors are equally long."""
    strengths = {'S': 0.6, 'P': 1.0, 'L': 0.5, 'M': 0.75}

    def one(self, arm, text, context):
        v = super().one(arm, text, context)
        if of_dataset(text):
            place = text.rsplit(' ', 1)[0].split(' ')[-2:]
            v = v + rng(arm, 'abstract', *place).normal(size=12) * 0.8
            v = (v + rng(arm, text).normal(size=12) * 0.35) * rng(arm, text, '!').uniform(0.5, 6)
        return v


def abstracts(tag, n, longest=5):
    """Invented abstracts; every sentence names its split, abstract and place."""
    got = []
    for a in range(n):
        labels = [ROLES[(a + i) % 5] for i in range(3 + a % (longest - 2))]
        got.append({'sentences': [f'{WORDS[lab]} {tag} {a} {i}' for i, lab in enumerate(labels)],
                    'labels': labels, 'confs': [1.0] * len(labels)})
    return got


class World(unittest.TestCase):
    """A small invented copy of everything on disk, with the pins changed to it."""
    kind = FakeEncoder

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.at = pc.Paths(data=root / 'data', out=root / 'data' / 'bm07', model=root / 'model', onnx=root / 'onnx',
                           record=root / 'public_context.json')
        self.at.data.mkdir()
        self.rows = self.invent()
        for s, rows in self.rows.items():
            (self.at.data / f'{s}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        sha = {s: pr.sha256(self.at.data / f'{s}.jsonl') for s in pr.SPLITS}
        pins = {}
        for folder, files in ((self.at.model, {'config.json': b'{}', 'pytorch_model.bin': b'weights'}),
                              (self.at.onnx, {'model.onnx': b'onnx', 'tokenizer.json': b'tok'})):
            folder.mkdir()
            for f, d in files.items():
                (folder / f).write_bytes(d)
            pins[folder.name] = {f: digest(d) for f, d in files.items()}
        for where, name, value in ((pr, 'SHA256', sha), (pr, 'COUNTS', pr.counts_of(self.at.data)),
                                   (pc, 'MODEL_SHA256', pins['model']), (pe, 'BASELINE_SHA256', pins['onnx'])):
            p = patch.object(where, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.encoder = self.kind()

    def invent(self):
        rows = {'train': abstracts('train', 20), 'dev': abstracts('dev', 6), 'test': abstracts('test', 5)}
        rows['train'][3]['sentences'][0] = rows['dev'][0]['sentences'][0]  # a train abstract repeats a read sentence
        return rows

    def freeze(self):
        def reference(at, texts):
            return FakeEncoder().encode('S', [pc.Input(t, ((0, len(t)),), (0,)) for t in texts])[0]
        return pc.freeze(self.at, reference=reference)

    def encode(self, encoder=None, merged=lambda record: True):
        self.encoder = encoder or self.encoder
        return pc.encode(self.at, load=lambda at: self.encoder, merged=merged)

    def run_all(self):
        self.freeze()
        self.encode()
        return pc.evaluate(self.at, **MERGED)

    def again(self):
        return pc._evaluate(self.at, pr.sha256(self.at.out / 'freeze.json'), self.at.out / 'results.json')

    def refuses(self, text, call, *args, **kw):
        with self.assertRaises(SystemExit) as caught:
            call(*args, **kw)
        self.assertIn(text, str(caught.exception))


# --- the row's constants ------------------------------------------------------------------------------------------

class PinTests(unittest.TestCase):
    def test_the_rows_encoder_arms_and_bars(self):
        self.assertEqual((pc.MODEL, pc.REVISION), ('BAAI/bge-m3', '5617a9f61b028005a4858fdac845db406aefb181'))
        self.assertEqual(pc.PRODUCTION.model.name, pc.REVISION)
        self.assertEqual(pc.POOLING, {'S': 'first', 'P': 'first', 'L': 'mean', 'M': 'mean'})
        self.assertEqual(pc.ARMS, ('S', 'P', 'L', 'M'))
        self.assertEqual(pe.BARS, {'better': 0.03, 'no_better': 0.01})
        self.assertEqual((pe.L2, public_roles_fit.TOL, public_roles_fit.MAX_ITER, pe.DRAWS, pe.K),
                         (0.01, 1e-5, 20_000, 2000, 5))
        self.assertEqual(pc.READINGS, (BETTER, NO_BETTER, UNDECIDED))
        self.assertEqual((pc.MAX_TOKENS, pc.BATCH, pc.BLOCK % pc.BATCH), (8192, 32, 0))

    def test_the_seed_is_its_own(self):
        self.assertEqual(pc.SEED, 91000106)
        self.assertNotIn(pc.SEED, {*pr.SEEDS.values(), public_roles_fit.SEED, pe.SEED})

    def test_the_weights_are_the_only_ones_in_the_folder_and_no_python_file_is(self):
        self.assertEqual(sorted(pc.MODEL_SHA256), [
            'config.json', 'pytorch_model.bin', 'sentencepiece.bpe.model', 'special_tokens_map.json', 'tokenizer.json',
            'tokenizer_config.json'])
        self.assertEqual(pc.MODEL_SHA256['tokenizer.json'], pe.BASELINE_SHA256['tokenizer.json'])


# --- what each arm reads ------------------------------------------------------------------------------------------

THREE = [{'sentences': ['Bees fly.', ' Cats nap. ', 'Dogs bark loudly.']}, {'sentences': ['One alone.']},
         {'sentences': ['Rain fell.', 'Roads flooded.']}]


class InputTests(unittest.TestCase):
    def test_the_sentence_alone(self):
        for arm in ('S', 'M'):
            got = pc.inputs(arm, THREE)
            self.assertEqual([i.text for i in got], ['Bees fly.', ' Cats nap. ', 'Dogs bark loudly.', 'One alone.',
                                                     'Rain fell.', 'Roads flooded.'])
            self.assertEqual([i.numbers for i in got], [(k,) for k in range(6)])
            self.assertEqual([i.spans for i in got], [((0, len(i.text)),) for i in got])

    def test_the_prefix_is_the_one_sentence_before_in_the_same_abstract(self):
        got = pc.inputs('P', THREE)
        self.assertEqual([i.text for i in got], [
            'Bees fly.', 'Bees fly.\n\n Cats nap. ', 'Cats nap.\n\nDogs bark loudly.', 'One alone.', 'Rain fell.',
            'Rain fell.\n\nRoads flooded.'])
        self.assertEqual([i.numbers for i in got], [(k,) for k in range(6)])

    def test_the_prefix_is_made_by_the_arm_with_its_defaults(self):
        calls = []

        def build(text, context, **options):
            calls.append((text, list(context), options))
            return contextual_prefix.build_prefixed_text(text, context, **options)
        with patch.object(pc, 'build_prefixed_text', build):
            pc.inputs('P', THREE[:1])
        self.assertEqual(calls, [('Bees fly.', [], {}), (' Cats nap. ', ['Bees fly.'], {}),
                                 ('Dogs bark loudly.', [' Cats nap. '], {})])
        long = pc.inputs('P', [{'sentences': ['x' * 300, 'end']}])[1].text
        self.assertEqual(long, 'x' * 256 + '\n\nend')

    def test_late_chunking_reads_the_abstract_once_joined_by_one_space(self):
        got = pc.inputs('L', THREE)
        self.assertEqual([i.text for i in got], ['Bees fly.  Cats nap.  Dogs bark loudly.', 'One alone.',
                                                 'Rain fell. Roads flooded.'])
        self.assertEqual([i.numbers for i in got], [(0, 1, 2), (3,), (4, 5)])
        for item, abstract in zip(got, THREE):
            self.assertEqual([item.text[a:b] for a, b in item.spans], abstract['sentences'])

    def test_nothing_of_one_abstract_reaches_another(self):
        rows = abstracts('train', 6)
        home = {k: a for k, a in enumerate(a for a, r in enumerate(rows) for _ in r['sentences'])}
        for arm in pc.ARMS:
            items = pc.inputs(arm, rows)
            self.assertEqual([k for i in items for k in i.numbers], list(range(len(home))))
            for item in items:
                mine = {home[k] for k in item.numbers}
                self.assertEqual(len(mine), 1)
                for a in set(range(6)) - mine:
                    self.assertNotIn(f' train {a} ', item.text)

    def test_an_unknown_arm_refuses(self):
        with self.assertRaises(SystemExit):
            pc.inputs('X', THREE)


class MeanTests(unittest.TestCase):
    """The faster mean against ``late_chunk`` itself."""

    def compare(self, text, spans, tokens, hidden=None):
        hidden = rng(text, len(tokens)).normal(size=(len(tokens), 7)) if hidden is None else hidden
        embedder = types.SimpleNamespace(embed_tokens=lambda asked: (hidden.tolist(), tokens))
        want = [v.values for v in late_chunking.late_chunk(text, spans, embedder, Level.SENTENCE)]
        noise = np.full((1, 7), 1e3)  # a special token on each side and padding: no characters
        got = pc.mean_over(np.concatenate([noise, hidden, noise, noise]), [(0, 0), *tokens, (0, 0), (0, 0)], spans)
        np.testing.assert_allclose(pe.unit(got)[0], want, rtol=0, atol=1e-12)
        return got

    def test_a_token_that_crosses_a_boundary_counts_for_both_sentences(self):
        text = 'Bees fly. Cats nap.'
        hidden = np.diag([1.0, 2, 4, 8, 16, 32, 64])
        got = self.compare(text, [(0, 9), (10, 19)], [(0, 4), (4, 8), (8, 11), (11, 14), (14, 15), (15, 18), (18, 19)],
                           hidden)
        self.assertEqual(np.flatnonzero(got[0]).tolist(), [0, 1, 2])
        self.assertEqual(np.flatnonzero(got[1]).tolist(), [2, 3, 4, 5, 6])
        np.testing.assert_allclose(got[0][:3], [1 / 3, 2 / 3, 4 / 3])

    def test_a_token_in_the_joining_space_counts_for_no_sentence(self):
        got = self.compare('Bees. Cats.', [(0, 5), (6, 11)], [(0, 5), (5, 6), (6, 11)], np.eye(3, 7))
        self.assertEqual([np.flatnonzero(v).tolist() for v in got], [[0], [2]])
        got = self.compare('Bees. Cats.', [(0, 5), (6, 11)], [(0, 5), (5, 11)], np.eye(2, 7))  # the space and the word
        self.assertEqual([np.flatnonzero(v).tolist() for v in got], [[0], [1]])

    def test_equal_on_many_invented_cuts(self):
        for seed in range(200):
            r = random.Random(seed)
            cuts = sorted(r.sample(range(1, 60), r.randint(6, 25)))
            tokens = [(a, b) for a, b in zip([0, *cuts], [*cuts, 60]) if r.random() > 0.05]
            bounds = sorted(r.sample(range(1, 59), r.randint(1, 4)))
            spans = [(a + (a > 0), b) for a, b in zip([0, *bounds], [*bounds, 60]) if b > a + (a > 0)]
            if all(any(b > x and a < y for a, b in tokens) for x, y in spans):
                self.compare('x' * 60, spans, tokens)

    def test_a_token_without_characters_counts_for_no_sentence(self):
        got = pc.mean_over(np.eye(4, 7), [(0, 2), (2, 2), (2, 4), (7, 7)], [(0, 4)])
        self.assertEqual(np.flatnonzero(got[0]).tolist(), [0, 2])

    def test_two_tokens_that_share_characters_both_count(self):
        """The tokenizer sometimes gives the word mark a token of its own on the word's first letter; ``late_chunk``
        refuses such a list as input."""
        hidden, tokens = np.eye(4, 7), [(0, 1), (2, 3), (2, 3), (4, 5)]
        with self.assertRaises(late_chunking.LateChunkingError):
            late_chunking.late_chunk('x + y', [(0, 3), (4, 5)], types.SimpleNamespace(
                embed_tokens=lambda t: (hidden.tolist(), tokens)), Level.SENTENCE)
        # the same tokens with every character written twice, so that the two have a half each
        self.compare('xx  ++  yy', [(0, 6), (8, 10)], [(0, 2), (4, 5), (5, 6), (8, 10)], hidden)
        got = pc.mean_over(hidden, tokens, [(0, 3), (4, 5)])
        np.testing.assert_allclose(got[:, :4], [[1 / 3, 1 / 3, 1 / 3, 0], [0, 0, 0, 1]])

    def test_a_sentence_that_lost_all_its_tokens_refuses(self):
        for tokens in ([(0, 4), (0, 0)], [(0, 4), (4, 5)], [(0, 0), (0, 0)]):
            with self.subTest(tokens=tokens), self.assertRaises(SystemExit) as caught:
                pc.mean_over(np.eye(2, 7), tokens, [(0, 4), (5, 9)])
            self.assertIn('no token', str(caught.exception))


# --- rules --------------------------------------------------------------------------------------------------------

class ReadingTests(unittest.TestCase):
    def test_every_bar(self):
        for diff, low, want in ((0.03, 1e-9, BETTER), (0.03, 0.0, UNDECIDED),
                                (math.nextafter(0.03, 0), 0.01, UNDECIDED), (0.5, -0.1, UNDECIDED),
                                (0.01, 0.005, UNDECIDED),
                                (math.nextafter(0.01, 0), 0.005, NO_BETTER), (0.0, -0.1, NO_BETTER),
                                (-0.4, -0.5, NO_BETTER), (0.02, -0.01, UNDECIDED)):
            with self.subTest(diff=diff, low=low):
                self.assertEqual(pc.reading(diff, low), want)

    def test_a_fit_that_did_not_converge_comes_first(self):
        for diff, low in ((0.5, 0.4), (-0.5, -0.6), (0.02, 0.0)):
            self.assertEqual(pc.reading(diff, low, converged=False), UNCONVERGED)

    def test_refuses_what_is_not_a_number(self):
        for diff, low in ((math.nan, 0.1), (0.1, math.nan), (None, 0.1), (0.1, None), (math.inf, 0.1), (True, 0.1)):
            with self.subTest(diff=diff, low=low), self.assertRaises(SystemExit):
                pc.reading(diff, low)

    def test_consequence_covers_every_pair(self):
        first, leaves, stays = pc.CONSEQUENCES
        self.assertIn('measured first on our own roles', first)
        self.assertIn('leaves the list of G-03.2 for BGE-M3', leaves)
        self.assertIn('stays on the list of G-03.2 undecided', stays)
        for one in (BETTER, NO_BETTER, UNDECIDED, UNCONVERGED):
            for two in (BETTER, NO_BETTER, UNDECIDED):
                want = first if one == two == BETTER else leaves if one == two == NO_BETTER else stays
                with self.subTest(one=one, two=two):
                    self.assertEqual(pc.consequence(one, two), want)
        for pair in (('good', BETTER), (BETTER, 'better than BGE-M3'), (BETTER, UNCONVERGED)):
            with self.subTest(pair=pair), self.assertRaises(SystemExit):
                pc.consequence(*pair)

    def test_opposite_signs(self):
        for context, pooling, want in ((0.1, -0.2, True), (-0.1, 0.2, True), (0.1, 0.2, False), (-0.1, -0.2, False),
                                       (0.0, -0.2, False), (0.1, 0.0, False), (1e-200, -1e-200, True)):
            with self.subTest(context=context, pooling=pooling):
                self.assertIs(pc.opposite(context, pooling), want)

    def test_a_centred_vector_counts_as_zero_under_1e_5(self):
        self.assertEqual(pe.unit(np.array([[2e-5, 0], [5e-6, 0]]))[0].tolist(), [[1, 0], [0, 0]])

    def test_draws_are_over_whole_abstracts(self):
        W = pc.draw_weights(7)
        idx = np.random.default_rng(91000106).integers(0, 7, (2000, 7))
        self.assertEqual(W.tolist(), [np.bincount(row, minlength=7).tolist() for row in idx])


class CountTests(World):
    def test_counts_the_inputs_of_each_arm(self):
        got = pc.count(self.at)
        sentences = sum(len(r['sentences']) for rows in self.rows.values() for r in rows)
        self.assertEqual(got['arms'], {'S': sentences, 'P': sentences, 'L': 31, 'M': sentences})
        self.assertEqual((got['inputs']['left_out_of_the_pool'], got['inputs']['read_abstracts']), (1, 11))
        self.assertEqual((got['line_breaks'], got['prefixes_cut']), (0, 0))
        self.assertEqual(got['longest_abstract_characters'],
                         max(len(' '.join(r['sentences'])) for rows in self.rows.values() for r in rows))

    def test_counts_prefixes_cut_and_refuses_line_breaks(self):
        rows = {'train': [{'sentences': ['x' * 257, 'y' * 256, 'z' * 999]}], 'dev': [], 'test': []}
        self.assertEqual(pc.shape_of(rows)['prefixes_cut'], 1)  # the last sentence of an abstract is no prefix
        for mark in '\n\r':
            rows['dev'] = [{'sentences': [f'a{mark}b']}]
            self.refuses('line break', pc.shape_of, rows)


# --- freeze -------------------------------------------------------------------------------------------------------

class FreezeTests(World):
    def test_verify_gives_ok_and_the_record_carries_the_freeze(self):
        self.freeze()
        self.assertTrue(pc.verify_freeze(self.at)['ok'])
        record = json.loads(self.at.record.read_text())
        self.assertEqual(record['freeze_sha256'], pr.sha256(self.at.out / 'freeze.json'))
        self.assertEqual((record['status'], record['row'], record['decision']), ('frozen', 'BM-07', 'D-157'))
        self.assertEqual((record['dataset_texts_encoded'], record['gpu_runs']), (0, 0))
        self.assertEqual(record['invented_onnx_sha256'], pr.sha256(self.at.out / 'invented-onnx.npy'))
        commands = record['step2_commands']
        self.assertEqual(set(commands), {'verify_freeze', 'encode', 'evaluate'})
        for name, claims, python in (('verify_freeze', ['cpu:2'], pe.CPU_PYTHON),
                                     ('evaluate', ['cpu:4'], pe.CPU_PYTHON),
                                     ('encode', ['gpu.3090:1', 'cpu:2'], pe.GPU_PYTHON)):
            words = shlex.split(commands[name])
            self.assertEqual([words[i + 1] for i, w in enumerate(words[:words.index('--')]) if w == '-c'], claims)
            self.assertTrue(words[words.index('-n') + 1].startswith('embed-write BM-07'))
            cap = claims[-1].split(':')[1]
            for lib in ('OPENBLAS', 'OMP', 'MKL'):
                self.assertIn(f'{lib}_NUM_THREADS={cap}', words)
            self.assertIn(python, words)
            self.assertIn(name.replace('_', '-'), words)

    def test_a_changed_byte_in_any_pinned_file_refuses(self):
        self.freeze()
        for path in (*(self.at.data / f'{s}.jsonl' for s in pr.SPLITS), *self.at.model.iterdir(),
                     *self.at.onnx.iterdir(), self.at.out / 'freeze.json', self.at.out / 'invented-onnx.npy',
                     self.at.record):
            with self.subTest(path=path.name):
                held = path.read_bytes()
                path.write_bytes(held + b' ')
                with self.assertRaises(SystemExit):
                    pc.verify_freeze(self.at)
                path.unlink()
                if path.parent == self.at.data:
                    with self.assertRaises(FileNotFoundError):  # BM-04's count opens the three files
                        pc.verify_freeze(self.at)
                else:
                    with self.assertRaises(SystemExit):
                        pc.verify_freeze(self.at)
                path.write_bytes(held)
        pc.verify_freeze(self.at)

    def test_a_changed_byte_in_any_pinned_code_file_refuses(self):
        self.freeze()
        real, files = pr.sha256, list(pc.code_hashes())
        for changed in files:
            def sha(path):
                return '0' * 64 if str(path).endswith(changed) else real(path)
            with self.subTest(file=changed), patch.object(pr, 'sha256', sha):
                self.refuses('code file', pc.verify_freeze, self.at)

    def test_no_freeze_on_another_model(self):
        for path in (self.at.model / 'pytorch_model.bin', self.at.onnx / 'model.onnx'):
            held = path.read_bytes()
            path.write_bytes(held + b' ')
            self.refuses('another sha256 than the pin', self.freeze)
            path.write_bytes(held)
        self.assertFalse(self.at.record.exists())

    def test_a_changed_rule_or_an_extra_file_refuses(self):
        self.freeze()
        for name, value, key in (('SEED', 1, 'seed'), ('MAX_TOKENS', 512, 'max_tokens'), ('BLOCK', 64, 'block'),
                                 ('ONNX_TOLERANCE', 1.0, 'onnx_tolerance')):
            with self.subTest(name=name), patch.object(pc, name, value):
                self.refuses(key, pc.verify_freeze, self.at)
        with patch.object(pe, 'BARS', {**pe.BARS, 'better': 0.02}):
            self.refuses('bars', pc.verify_freeze, self.at)
        for folder in (self.at.model, self.at.onnx):  # another weight file would be loaded instead of the pinned one
            stray = folder / 'model.safetensors'
            stray.write_text('x')
            self.refuses('unexpected', pc.verify_freeze, self.at)
            self.refuses('unexpected', self.freeze)
            stray.unlink()

    def test_the_freeze_stands_once_step_2_began(self):
        self.freeze()
        self.freeze()
        for make, remove in ((lambda p: p.write_text('{}'), Path.unlink), (Path.mkdir, Path.rmdir)):
            path = self.at.out / ('results.json' if remove is Path.unlink else 'encode')
            make(path)
            self.refuses('step 2', self.freeze)
            self.refuses('step 2', pc.verify_freeze, self.at)
            self.assertTrue(pc.verify_freeze(self.at, allow_step2=True)['ok'])
            remove(path)
        (self.at.out / 'stray.txt').write_text('x')
        self.refuses('unknown', pc.verify_freeze, self.at)

    def test_the_files_beside_stay_untouched(self):
        for name in ('freeze.json', 'fit.json'):
            (self.at.data / name).write_text('bm04')
        self.run_all()
        self.assertEqual({p.name for p in self.at.data.iterdir()},
                         {'train.jsonl', 'dev.jsonl', 'test.jsonl', 'freeze.json', 'fit.json', 'bm07'})
        self.assertEqual((self.at.data / 'freeze.json').read_text(), 'bm04')

    def test_the_reference_is_bm04s_encoder_on_the_invented_sentences_only(self):
        from experiments import epistemic_corpus as ec
        from service.candidates import CANDIDATES, OnnxEmbedder
        asked = []

        class Tokenizer:
            def encode_batch(self, texts):
                asked.extend(texts)
                return [types.SimpleNamespace(ids=[0, 5 + len(t), 2], attention_mask=[1, 1, 1]) for t in texts]

        class Session:
            def run(self, names, feeds):
                return [[[[float(row[1])] + [1.0] * 1023] for row in feeds['input_ids']]]
        made = []

        def bge_m3(folder, threads):
            made.append((folder, threads))
            return OnnxEmbedder(CANDIDATES[0], folder, session=Session(), tokenizer=Tokenizer())
        with patch.object(ec, 'bge_m3', bge_m3), patch.dict(os.environ, {'OMP_NUM_THREADS': '3'}):
            got = pc.onnx_vectors(self.at, ['one', 'three'])
        self.assertEqual((made, sorted(asked)), ([(self.at.onnx, 3)], ['one', 'three']))
        np.testing.assert_allclose(got[:, 0] / got[:, 1], [8, 10], rtol=1e-6)
        seen = []
        pc.freeze(self.at, reference=lambda at, texts: seen.extend(texts) or np.eye(len(texts), 12))
        self.assertEqual(seen, [t for triple in pe.INVENTED for t in triple])


# --- the check before every run -----------------------------------------------------------------------------------

class CheckTests(unittest.TestCase):
    texts = [t for triple in pe.INVENTED for t in triple]

    def reference(self):
        return FakeEncoder().encode('S', [pc.Input(t, ((0, len(t)),), (0,)) for t in self.texts])[0]

    def check(self, **kw):
        return pc.check_arms(FakeEncoder(**kw).encode, self.reference())

    def test_passes_and_reports_every_arm(self):
        got = self.check()
        self.assertEqual(set(got['arms']), set(pc.ARMS))
        for arm in pc.ARMS:
            self.assertEqual(len(got['arms'][arm]['triples']), len(pe.INVENTED))
        self.assertLessEqual(got['largest_difference_to_onnx'], pc.ONNX_TOLERANCE)
        self.assertEqual(set(got['smallest_change_by_context']), {'P', 'L'})

    def test_stops_on_wrong_meaning_and_on_batch_dependence_in_any_arm(self):
        for arm in pc.ARMS:
            for broken, text in (('meaning', 'paraphrase'), ('batch', 'in a batch')):
                with self.subTest(arm=arm, broken=broken), self.assertRaises(SystemExit) as caught:
                    self.check(broken=(broken, arm))
                self.assertIn(text, str(caught.exception))
                self.assertIn(f'arm {arm}', str(caught.exception))

    def test_stops_when_s_is_not_the_onnx_copy(self):
        self.assertEqual((pc.ONNX_TOLERANCE, pe.BATCH_TOLERANCE), (1e-4, 1e-4))
        for drift, stops in ((pc.ONNX_TOLERANCE / 30, False), (pc.ONNX_TOLERANCE * 30, True)):
            with self.subTest(drift=drift):
                # the same drift in P keeps 'no context: P is S' true, so that this check alone decides
                class Both(FakeEncoder):
                    def one(self, arm, text, context):
                        v = super().one(arm, text, context)
                        return v + drift * rng('d').normal(size=12) if arm in 'SP' else v
                with (self.assertRaises(SystemExit) if stops else contextlib.nullcontext()) as caught:
                    pc.check_arms(Both().encode, self.reference())
                if stops:
                    self.assertIn('ONNX', str(caught.exception))

    def test_stops_when_context_does_nothing_or_does_not_matter(self):
        for arm in ('P', 'L'):
            for broken in ('deaf', 'one context for all', 'deaf to the first context', 'deaf in one sentence'):
                with self.subTest(arm=arm, broken=broken), self.assertRaises(SystemExit) as caught:
                    self.check(broken=(broken, arm))
                self.assertIn('does not change', str(caught.exception))

    def test_stops_when_an_arm_without_context_is_not_its_control(self):
        for arm, control in (('P', 'S'), ('L', 'M')):
            with self.subTest(arm=arm), self.assertRaises(SystemExit) as caught:
                self.check(broken=('onnx', arm), drift=0.02)
            self.assertIn(f'without context arm {arm} is not arm {control}', str(caught.exception))

    def test_only_invented_sentences_and_the_sentence_itself_alone(self):
        encoder = FakeEncoder()
        pc.check_arms(encoder.encode, self.reference())
        allowed = {*self.texts, *pc.CONTEXTS}
        for arm, items in encoder.seen:
            self.assertLessEqual(len(items), pc.BATCH)
            for item in items:
                rest = item.text
                for t in sorted(allowed, key=len, reverse=True):
                    rest = rest.replace(t, '')
                self.assertEqual(rest.strip(), '')
        for arm in pc.ARMS:
            alone = [i[0] for a, i in encoder.seen if a == arm and len(i) == 1]
            self.assertEqual(alone, [pc.inputs(arm, [{'sentences': [pc.CONTEXTS[0], t]}])[-1]._replace(
                numbers=alone[0].numbers) for t in self.texts])  # with its context, where the arm has one


# --- encode -------------------------------------------------------------------------------------------------------

class EncodeTests(World):
    def setUp(self):
        super().setUp()
        small = patch.object(pc, 'BLOCK', 8)  # before the freeze, which pins it
        small.start()
        self.addCleanup(small.stop)
        self.freeze()
        self.folder = self.at.out / 'encode'

    def dataset_items(self, encoder):
        return [(arm, i) for arm, items in encoder.seen for i in items if of_dataset(i.text)]

    def test_refuses_without_a_matching_merged_record(self):
        self.refuses('origin/main', self.encode, merged=lambda record: False)
        self.at.record.write_text(self.at.record.read_text().replace('"frozen"', '"draft"'))
        self.refuses('record', self.encode)
        self.at.record.unlink()
        self.refuses('record', self.encode)
        self.assertEqual((self.encoder.seen, self.folder.exists()), ([], False))

    def test_the_check_comes_before_any_text_of_the_dataset(self):
        for broken in (('meaning', 'L'), ('batch', 'M'), ('deaf', 'P')):
            with self.subTest(broken=broken):
                self.refuses('check failed', self.encode, FakeEncoder(broken=broken))
                self.assertEqual(self.dataset_items(self.encoder), [])
                self.assertFalse((self.folder / 'run.json').exists())

    def test_the_stored_onnx_vectors_are_what_s_is_compared_with(self):
        np.save(self.at.out / 'invented-onnx.npy', np.eye(15, 12))
        with patch.object(pc, 'verify_freeze', lambda at, allow_step2: {'freeze_sha256': 'x'}):
            self.refuses('ONNX', self.encode)

    def test_needs_the_card_the_format_and_the_versions(self):
        good = self.encoder.environment
        for change in ({'device': 'cpu'}, {'device': 'NVIDIA RTX A2000 12GB'}, {'number_format': 'float16'},
                       {'versions': {**pe.VERSIONS['gpu'], 'torch': '1.0'}}):
            with self.subTest(change=change):
                self.refuses('needs', self.encode, FakeEncoder({**good, **change}))
                self.assertEqual(self.encoder.seen, [])

    def test_every_arm_reads_its_own_inputs_once_shortest_first(self):
        got = self.encode()
        mine = self.dataset_items(self.encoder)
        for arm in pc.ARMS:
            want = [i for s in pr.SPLITS for i in pc.inputs(arm, self.rows[s])]
            self.assertEqual(sorted(i for a, i in mine if a == arm), sorted(want))
            self.assertEqual(got['inputs'][arm], len(want))
            self.assertEqual(got['cut'][arm], 0)
        for arm, items in self.encoder.seen:
            if of_dataset(items[0].text):
                self.assertLessEqual(len(items), 8)
                self.assertEqual([len(i.text) for i in items], sorted(len(i.text) for i in items))
        self.assertEqual([p.name for p in self.folder.iterdir() if p.suffix == '.part'], [])
        self.refuses('already', self.encode)

    def test_cut_inputs_are_counted_for_each_arm(self):
        class Cuts(FakeEncoder):
            def encode(self, arm, items):
                return super().encode(arm, items)[0], 2 * of_dataset(items[0].text) * (arm == 'L')
        got = self.encode(Cuts())
        blocks = sum(a == 'L' and of_dataset(i[0].text) for a, i in self.encoder.seen)
        self.assertGreater(blocks, 3)
        self.assertEqual(got['cut'], {'S': 0, 'P': 0, 'L': 2 * blocks, 'M': 0})

    def test_continues_after_an_interruption_without_encoding_twice(self):
        with self.assertRaises(RuntimeError):
            self.encode(FakeEncoder(fail_after=5))
        stored = {p.name: p.read_bytes() for p in self.folder.glob('*.npz')}
        self.assertEqual(len(stored), 5)
        first = self.dataset_items(self.encoder)[:40]
        got = self.encode(FakeEncoder())
        mine = self.dataset_items(self.encoder)
        self.assertFalse([x for x in first if x in mine])
        self.assertEqual(len(first) + len(mine), sum(got['inputs'].values()))
        self.assertEqual({n: (self.folder / n).read_bytes() for n in stored}, stored)
        self.assertEqual([set(s['check']['arms']) for s in got['sessions']], [set(pc.ARMS)] * 2)

    def test_a_block_is_whole_or_absent(self):
        def half(path, data):
            path.with_name(path.name + '.part').write_bytes(data[:9])
            raise RuntimeError('power cut')
        real = pe._write_bytes
        with patch.object(pe, '_write_bytes', lambda p, d: (half if p.suffix == '.npz' else real)(p, d)), \
                self.assertRaises(RuntimeError):
            self.encode()
        self.assertEqual(list(self.folder.glob('*.npz')), [])
        self.encode(FakeEncoder())
        pc.evaluate(self.at, **MERGED)

    def test_never_mixes_two_runs(self):
        with self.assertRaises(RuntimeError):
            self.encode(FakeEncoder(fail_after=2))
        other = {**self.encoder.environment, 'cuda': 'another'}
        self.refuses('never mixed', self.encode, FakeEncoder(other))
        path = self.folder / 'run.json'
        held = json.loads(path.read_text())
        path.write_text(json.dumps({**held, 'freeze_sha256': '0' * 64}))
        self.refuses('never mixed', self.encode, FakeEncoder())
        path.write_text(json.dumps({**held, 'run_id': '0' * 32}))
        self.refuses('another run', self.encode, FakeEncoder())
        path.unlink()
        self.refuses('another run', self.encode, FakeEncoder())

    def test_a_block_of_another_arm_is_not_taken(self):
        self.encode()
        (self.folder / 'done.json').unlink()
        (self.folder / 'S-dev-000.npz').write_bytes((self.folder / 'M-dev-000.npz').read_bytes())
        self.refuses('another run', self.encode, FakeEncoder())

    def test_refuses_vectors_that_are_not_finite_zero_or_missing(self):
        for broken in ('nan', 'zero', 'short'):
            for arm in ('S', 'L'):
                with self.subTest(broken=broken, arm=arm):
                    shutil.rmtree(self.folder, ignore_errors=True)  # a run of its own, not a continuation
                    self.refuses('missing, zero or not finite', self.encode, FakeEncoder(broken=(broken, arm)))
                    self.assertEqual([p.name for p in self.folder.glob(f'{arm}-*.npz')], [])
                    self.assertFalse((self.folder / 'done.json').exists())

    def test_no_socket_and_one_run_at_a_time(self):
        class Calls(FakeEncoder):
            def encode(self, arm, items):
                socket.create_connection(('192.0.2.1', 443), timeout=0.01)
        with self.assertRaises(PermissionError):
            self.encode(Calls())
        with pe.run_lock(self.folder):
            self.refuses('running', self.encode, FakeEncoder())


# --- evaluate, against a reference written from the row -----------------------------------------------------------

def length_one(v):
    size = math.sqrt(math.fsum(float(x) ** 2 for x in v))
    return np.asarray(v, float) / size if size > 1e-5 else np.zeros(len(v))


def place_columns(train, read):
    """BM-04's arm A from its description: index from the start, index from the end, fifth, sentence count, length."""
    cuts = np.quantile([len(t.split()) for t, *_ in train], [0.2, 0.4, 0.6, 0.8])

    def row(item):
        text, _, _, i, n = item
        hot = [min(i, 9), 10 + min(n - 1 - i, 9), 20 + 5 * i // n, 25 + min(n, 15) - 1,
               40 + sum(len(text.split()) >= c for c in cuts)]
        return [float(k in hot) for k in range(45)]
    return np.array([row(x) for x in train]), np.array([row(x) for x in read])


def reference(rows, one) -> dict:
    """What ``evaluate`` has to give. ``one(arm, text, context)`` is the encoder; no function of the module is used."""
    def items(s):
        return [(t, lab, (s, a), i, len(r['labels'])) for a, r in enumerate(rows[s])
                for i, (t, lab) in enumerate(zip(r['sentences'], r['labels']))]
    train, read = items('train'), items('dev') + items('test')
    groups = [(s, a) for s in ('dev', 'test') for a in range(len(rows[s]))]
    drawn = np.random.default_rng(91000106).integers(0, len(groups), (2000, len(groups)))
    times = np.array([[list(row).count(g) for g in range(len(groups))] for row in drawn])
    weight = times[:, [groups.index(x[2]) for x in read]]
    parts = {'all': np.ones(len(read), bool), **{s: np.array([x[2][0] == s for x in read]) for s in ('dev', 'test')}}
    texts = {x[0] for x in read}
    pool = [i for i, x in enumerate(train) if x[0] not in texts]
    y = np.array([x[1] for x in read])
    where = place_columns(train, read)

    def vectors(arm, side):
        got = []
        for text, _, (s, a), i, _ in side:
            sentences = rows[s][a]['sentences']
            context = {'P': sentences[i - 1] if i else '',
                       'L': ''.join(f'{x} ' for x in sentences[:i]) + ''.join(f' {x}' for x in sentences[i + 1:])
                       }.get(arm, '')
            got.append(length_one(np.float32(one(arm, text, context))))
        homes = [x[2] for x in side]
        return np.array([v - np.mean([u for u, h in zip(got, homes) if h == g], axis=0) for v, g in zip(got, homes)])

    def predicted(T, Z):
        mean, spread = T.mean(0), T.std(0) + 1e-6
        theta = newton((T - mean) / spread, np.array([ROLES.index(x[1]) for x in train]), 0.01)
        scores = (Z - mean) / spread @ theta[:-1] + theta[-1]
        two = np.sort(scores, axis=1)[:, -2:]
        assert (two[:, 1] - two[:, 0]).min() > 1e-4  # no prediction hangs on where the fit stops
        return np.array([ROLES[i] for i in scores.argmax(1)])

    def f1(w, roles):
        return {k: 2 * (w @ ((roles == k) & (y == k))) / np.maximum(w @ (roles == k) + w @ (y == k), 1) for k in ROLES}

    def kappa(a, b):
        chance = sum((a == k).mean() * (b == k).mean() for k in ROLES)
        return ((a == b).mean() - chance) / (1 - chance)

    def role_figures(roles, p='all'):
        return {'macro_f1': sum(f1(parts[p].astype(int), roles).values()) / 5,
                'kappa': kappa(roles[parts[p]], y[parts[p]])}
    arms, draws, predictions = {}, {}, {}
    fifth = {id(x): 5 * x[3] // x[4] for x in (*train, *read)}
    for arm in 'SPLM':
        T, Z = vectors(arm, train), vectors(arm, read)
        roles = predicted(np.hstack([where[0], T]), np.hstack([where[1], Z]))
        alone = predicted(T, Z)
        P, near = np.array([length_one(T[i]) for i in pool]), []
        for z in Z:
            cosines = [round(float(c), 12) for c in P @ length_one(z)]
            near.append([pool[j] for j in sorted(range(len(pool)), key=lambda j: (-cosines[j], j))[:5]])
        hit = np.array([sum(train[i][1] == lab for i in row) for row, lab in zip(near, y)])
        fifths = [[fifth[id(train[i])] == fifth[id(x)] for i in row] for row, x in zip(near, read)]
        arms[arm] = {
            'task1': role_figures(roles), 'task2': {'p_at_5': hit.mean() / 5},
            'zero_vectors': {'pool': sum(not p.any() for p in P), 'read': sum(not length_one(z).any() for z in Z)},
            'beside': {
                'vectors_alone': role_figures(alone), 'same_fifth': float(np.mean(fifths)),
                'dev_test_apart': {p: {**role_figures(roles, p), 'p_at_5': hit[parts[p]].mean() / 5}
                                   for p in ('dev', 'test')},
                'roles': {k: {'read_sentences': int((y == k).sum()), 'f1': f1(parts['all'].astype(int), roles)[k],
                              'recall': (roles[y == k] == k).mean(), 'p_at_5': hit[y == k].mean() / 5} for k in ROLES}}}
        predictions[arm] = {'roles': roles.tolist(), 'vectors_alone': alone.tolist(), 'neighbours': near}
        with np.errstate(invalid='ignore'):
            draws[arm] = {p: {'macro_f1': sum(f1(weight * m, roles).values()) / 5,
                              'p_at_5': (weight * m) @ hit / (5 * (weight * m).sum(1))} for p, m in parts.items()}

    def minus(a, b, p, key, figure):
        d = [x - z for x, z in zip(draws[a][p][key], draws[b][p][key]) if not math.isnan(x - z)]
        return {'difference': figure(arms[a])[key] - figure(arms[b])[key],
                'interval': list(np.quantile(d, [0.025, 0.975])), 'left_out': 2000 - len(d)}
    contrasts = {}
    for a, b in (x.split(' minus ') for x in CONTRASTS):
        contrasts[f'{a} minus {b}'] = {
            'task1': minus(a, b, 'all', 'macro_f1', lambda arm: arm['task1']),
            'task2': minus(a, b, 'all', 'p_at_5', lambda arm: arm['task2']),
            'dev_test_apart': {p: {k: minus(a, b, p, k, lambda arm: arm['beside']['dev_test_apart'][p])
                                   for k in ('macro_f1', 'p_at_5')} for p in ('dev', 'test')}}
    for name in CONTRASTS[:2]:
        for t in ('task1', 'task2'):
            d = contrasts[name][t]
            d['reading'] = (BETTER if d['difference'] >= 0.03 and d['interval'][0] > 0 else
                            NO_BETTER if d['difference'] < 0.01 else UNDECIDED)
        both = {contrasts[name][t]['reading'] for t in ('task1', 'task2')}
        contrasts[name]['consequence'] = pc.CONSEQUENCES[0 if both == {BETTER} else 1 if both == {NO_BETTER} else 2]
    place = predicted(*where)
    predictions['position_and_length_alone'] = place.tolist()
    return {
        'read_sentences': len(read), 'read_abstracts': len(groups), 'pool': len(pool),
        'left_out_of_the_pool': len(train) - len(pool), 'arms': arms, 'predictions': predictions,
        'position_and_length_alone': role_figures(place), 'readings': {k: contrasts[k] for k in CONTRASTS[:2]},
        'beside': {**{k: contrasts[k] for k in CONTRASTS[2:]}, 'opposite_signs': {
            t: contrasts['L minus M'][t]['difference'] * contrasts['M minus S'][t]['difference'] < 0
            for t in ('task1', 'task2')}}}


class ReferenceTests(World):
    """Weak, unequal vectors; abstracts repeated in ``train`` from both read splits; abstracts of one sentence."""
    kind, seed = WeakEncoder, 1

    def invent(self):
        r = random.Random(self.seed)

        def some(tag, n):
            got = []
            for a in range(n):
                labels = r.choices(ROLES, (3, 2, 3, 3, 1), k=1 if a == 2 else r.randint(3, 12))
                # the read sentences are longer, so that cut points for the length taken from them would differ
                most = 6 if tag == 'train' else 12
                got.append({'sentences': [f'{"so " * r.randint(0, most)}{WORDS[lab]} {tag} {a} {i}'
                                          for i, lab in enumerate(labels)],
                            'labels': labels, 'confs': [1.0] * len(labels)})
            return got
        rows = {'train': some('train', 50), 'dev': some('dev', 16), 'test': some('test', 10)}
        for at, (split, a) in {4: ('dev', 0), 9: ('dev', 5), 15: ('test', 1), 21: ('test', 4), 30: ('test', 7)}.items():
            rows['train'][at] = json.loads(json.dumps(rows[split][a]))
        return rows

    def setUp(self):
        super().setUp()
        plain = self.kind.one

        def one(encoder, arm, text, context):  # words in front change the length, not the role
            bare = text.replace('so ', '')
            return plain(encoder, arm, bare, context) + (rng(text).normal(size=12) * 0.1 if of_dataset(text) else 0)
        p = patch.object(self.kind, 'one', one)
        p.start()
        self.addCleanup(p.stop)

    def agrees(self, got, want, where=''):
        if isinstance(want, dict):
            for k, v in want.items():
                self.agrees(got[k], v, f'{where}/{k}')
        elif isinstance(want, list):
            self.assertEqual(len(got), len(want), where)
            for i, v in enumerate(want):
                self.agrees(got[i], v, f'{where}/{i}')
        elif isinstance(want, float):
            self.assertAlmostEqual(got, want, delta=1e-12, msg=where)
        else:
            self.assertEqual(got, want, where)

    def test_every_figure_interval_and_reading(self):
        fits, real, read = [], public_roles_fit.minimise, []

        def fitted(X, y, classes, l2, max_iter):
            fits.append((X.shape, classes, l2, max_iter))
            return real(X, y, classes, l2, max_iter)

        def reads(difference, low, converged=True, _real=pc.reading):
            read.append((difference, low))
            return _real(difference, low, converged)
        with patch.object(public_roles_fit, 'minimise', fitted), patch.object(pc, 'reading', reads):
            got = self.run_all()
        stored = json.loads((self.at.out / 'results.json').read_text())
        want = reference(self.rows, self.encoder.one)
        self.agrees(stored, want)
        self.agrees(got, {k: v for k, v in want.items() if k != 'predictions'})
        self.assertNotIn('predictions', got)
        # every fit on all of train; task 1 has the 45 columns of position and length in every arm
        n = sum(len(r['labels']) for r in self.rows['train'])
        self.assertEqual(sorted(fits), sorted([((n, 45), 5, 0.01, 20_000)] + [((n, 57), 5, 0.01, 20_000)] * 4
                                              + [((n, 12), 5, 0.01, 20_000)] * 4))
        tasks = [got['readings'][c][t] for c in CONTRASTS[:2] for t in ('task1', 'task2')]
        self.assertEqual(read, [(t['difference'], t['interval'][0]) for t in tasks])
        # the example is worth something: no two arms agree, and the readings differ
        for figure in (lambda a: a['task1']['macro_f1'], lambda a: a['task2']['p_at_5'],
                       lambda a: a['beside']['vectors_alone']['macro_f1'], lambda a: a['beside']['same_fifth']):
            self.assertEqual(len({figure(got['arms'][a]) for a in pc.ARMS}), 4)
        self.assertGreaterEqual(len({t['reading'] for t in tasks}), 2)

    def test_a_reading_at_the_bar_uses_the_unrounded_difference(self):
        stored = self.run_all()['readings']
        exact = [(c, t, stored[c][t]['difference']) for c in CONTRASTS[:2] for t in ('task1', 'task2')
                 if stored[c][t]['interval'][0] > 0]
        self.assertTrue(exact)
        for name, task, d in exact:
            for bar, want in ((d, BETTER), (math.nextafter(d, 1), UNDECIDED)):
                with self.subTest(name=name, task=task, bar=bar), \
                        patch.object(pe, 'BARS', {'better': bar, 'no_better': 0}):
                    self.assertEqual(self.again()['readings'][name][task]['reading'], want)


class FewAbstractsTests(World):
    def invent(self):
        return {**super().invent(), 'dev': abstracts('dev', 3), 'test': abstracts('test', 2)}

    def test_a_draw_without_a_split_has_no_share_and_is_counted(self):
        got = self.run_all()
        drawn = np.random.default_rng(91000106).integers(0, 5, (2000, 5))
        for split, n in (('dev', int((drawn >= 3).all(1).sum())), ('test', int((drawn < 3).all(1).sum()))):
            self.assertGreater(n, 0)
            for contrast in (*got['readings'].values(), got['beside']['L minus M'], got['beside']['M minus S']):
                apart = contrast['dev_test_apart'][split]
                self.assertEqual((apart['p_at_5']['left_out'], apart['macro_f1']['left_out']), (n, 0))
                self.assertEqual((contrast['task1']['left_out'], contrast['task2']['left_out']), (0, 0))


class EvaluateTests(World):
    def test_a_full_pass_on_invented_abstracts(self):
        got = self.run_all()
        strong, weak = got['readings']['P minus S'], got['readings']['L minus S']
        self.assertEqual({strong[t]['reading'] for t in ('task1', 'task2')}, {BETTER})
        self.assertEqual(strong['consequence'], pc.CONSEQUENCES[0])
        self.assertNotEqual(weak['consequence'], pc.CONSEQUENCES[0])
        for a in pc.ARMS:
            self.assertTrue(got['arms'][a]['fit']['converged'])
            self.assertTrue(got['arms'][a]['beside']['vectors_alone']['fit']['converged'])
        self.assertTrue(got['position_and_length_alone']['fit']['converged'])
        text = (self.at.out / 'results.json').read_text()
        for words in WORDS.values():
            self.assertNotIn(words, text)
        self.refuses('already', pc.evaluate, self.at, **MERGED)

    def test_the_same_draws_for_every_arm_and_both_tasks(self):
        calls = []

        def once(n, _real=pc.draw_weights):
            calls.append(n)
            return _real(n)
        with patch.object(pc, 'draw_weights', once):
            got = self.run_all()
        self.assertEqual(calls, [11])
        self.assertEqual((got['seed'], got['draws']), (91000106, 2000))

    def test_a_fit_that_does_not_converge_decides_task_1_only(self):
        self.run_all()
        real = public_roles_fit.minimise
        place = pr.arm_a(pr.rows_of(self.rows['train']), [])[0]
        X = {}
        for a in pc.ARMS:  # which fit is which, from the columns it gets
            V = self.encoder.encode(a, pc.inputs(a, self.rows['train']))[0]
            V = np.hstack([place, pr.centre(pe.unit(V)[0], [r['abs'] for r in pr.rows_of(self.rows['train'])])])
            X[a] = pr._std(V, V)[0]
        for stopped, undecided in (('S', {'P', 'L'}), ('P', {'P'}), ('L', {'L'}), ('M', set()), ('alone', set())):
            def stops_early(A, y, classes, l2, max_iter):
                hit = A.shape[1] in (12, 45) if stopped == 'alone' else (
                    A.shape[1] == 57 and np.allclose(A, X[stopped], atol=1e-9))
                return real(A, y, classes, l2, 1 if hit else max_iter)
            with self.subTest(stopped=stopped), patch.object(public_roles_fit, 'minimise', stops_early):
                got = self.again()
                self.assertEqual({a for a in pc.ARMS if not got['arms'][a]['fit']['converged']},
                                 {stopped} & set(pc.ARMS))
                self.assertEqual({a for a in 'PL' if got['readings'][f'{a} minus S']['task1']['reading'] ==
                                  UNCONVERGED}, undecided)
                for a in 'PL':
                    self.assertNotEqual(got['readings'][f'{a} minus S']['task2']['reading'], UNCONVERGED)
                self.assertEqual(got['readings']['P minus S']['consequence'],
                                 pc.CONSEQUENCES[2 if 'P' in undecided else 0])

    def test_what_is_said_when_context_and_pooling_pull_apart(self):
        self.freeze()
        self.encode(FakeEncoder(strengths={'S': 4.0, 'P': 4.0, 'L': 4.0, 'M': 0.2}))
        got = pc.evaluate(self.at, **MERGED)['beside']
        self.assertGreater(got['L minus M']['task2']['difference'], 0)
        self.assertLess(got['M minus S']['task2']['difference'], 0)
        self.assertTrue(got['opposite_signs']['task2'])
        self.assertIn("MV-92's fall cannot be read as the effect of context", got['opposite_signs']['if_true'])
        self.assertNotIn('reading', got['L minus M']['task1'])

    def test_bm06_beside_when_it_exists(self):
        got = self.run_all()
        self.assertIsNone(got['beside']['S_minus_BM06'])
        path = self.at.data / 'bm06' / 'results.json'
        path.parent.mkdir()
        path.write_text(json.dumps({'row': 'BM-06', 'arms': {'bge-m3': {
            'task1': {'macro_f1': 0.25, 'kappa': 0.5}, 'task2': {'p_at_5': 0.125}}}}))
        beside = self.again()['beside']['S_minus_BM06']
        mine = got['arms']['S']
        self.assertEqual(beside, {'results_sha256': pr.sha256(path),
                                  'macro_f1_vectors_alone': mine['beside']['vectors_alone']['macro_f1'] - 0.25,
                                  'kappa_vectors_alone': mine['beside']['vectors_alone']['kappa'] - 0.5,
                                  'p_at_5': mine['task2']['p_at_5'] - 0.125})
        path.write_text(json.dumps({'row': 'BM-04'}))
        self.refuses('BM-06', self.again)

    def test_refuses_an_unfinished_or_changed_encoding(self):
        self.freeze()
        self.refuses('not finished', pc.evaluate, self.at, **MERGED)
        self.encode()
        self.refuses('origin/main', pc.evaluate, self.at, merged=lambda record: False)
        block = self.at.out / 'encode' / 'L-test-000.npz'
        held = block.read_bytes()
        block.write_bytes(held + b'x')
        self.refuses('changed', pc.evaluate, self.at, **MERGED)
        block.write_bytes(held)
        path = self.at.out / 'encode' / 'done.json'
        kept = path.read_text()
        done = json.loads(kept)
        fewer = dict(list(done['blocks'].items())[1:])
        for change, text in (({'freeze_sha256': '0' * 64}, 'another freeze'), ({'blocks': fewer}, 'another freeze'),
                             ({'environment': {**done['environment'], 'device': 'cpu'}}, 'needs'),
                             ({'environment': {**done['environment'], 'number_format': 'float16'}}, 'needs'),
                             ({'run_id': '0' * 32}, 'another run')):
            with self.subTest(change=list(change)):
                path.write_text(json.dumps({**done, **change}))
                self.refuses(text, pc.evaluate, self.at, **MERGED)
        path.write_text(kept)
        (self.at.model / 'config.json').write_bytes(b'{ }')
        self.refuses('sha256', pc.evaluate, self.at, **MERGED)
        self.assertFalse((self.at.out / 'results.json').exists())

    def test_no_socket_to_another_host(self):
        self.freeze()
        self.encode()

        def calls(*args, **kw):
            socket.create_connection(('192.0.2.1', 443), timeout=0.01)
        with patch.object(public_roles_fit, 'minimise', calls), self.assertRaises(PermissionError):
            pc.evaluate(self.at, **MERGED)


# --- the real encoder class and the trace, over stand-ins for the libraries ---------------------------------------

class StandIns:
    """Invented ``torch`` and ``transformers``: one token for each word, the end token last, padding on the right."""

    def __init__(self, card=pe.CARD, info=None, held=None):
        self.card, self.info, self.held = card, info or {}, held
        self.words, self.asked, self.batches = ['<s>', '<pad>', '</s>'], {}, []
        self.inference = self.evaluating = False

    def word(self, w):
        if w not in self.words:
            self.words.append(w)
        return self.words.index(w)

    def hidden(self, ids, mask):
        """First place: the topic of the whole input; other places: the word's own, shifted by the whole input."""
        out = np.full((*np.shape(ids), 12), 1e3, np.float32)
        for row, (tokens, seen) in enumerate(zip(np.asarray(ids).tolist(), np.asarray(mask).tolist())):
            own = [self.words[t] for t, m in zip(tokens, seen) if m]
            whole = invented_meaning(' '.join(own[1:-1]))
            whole = whole / np.linalg.norm(whole)
            out[row, 0] = whole
            near = rng('near', *own).normal(size=12) * 0.02
            for k, w in enumerate(own[1:], 1):
                out[row, k] = invented_meaning(w) + 0.1 * whole + near
        return out

    def modules(self):
        outer = self

        @contextlib.contextmanager
        def inference_mode():
            outer.inference = True
            yield
            outer.inference = False

        class Tokenizer:
            def __call__(self, texts, padding=False, truncation=False, max_length=None, return_tensors=None,
                         return_offsets_mapping=False):
                rows, at = [], []
                for t in texts:
                    spans, start = [], 0
                    for w in t.split():
                        start = t.index(w, start)
                        spans.append((start, start + len(w)))
                        start += len(w)
                    if truncation:
                        spans = spans[:max_length - 2]
                    rows.append([0, *(outer.word(t[a:b]) for a, b in spans), 2])
                    at.append([(0, 0), *spans, (0, 0)])
                if not padding:
                    return {'input_ids': rows}
                outer.batches.append(list(texts))
                width = max(map(len, rows))
                got = {'input_ids': [r + [1] * (width - len(r)) for r in rows],
                       'attention_mask': [[1] * len(r) + [0] * (width - len(r)) for r in rows]}
                if return_offsets_mapping:
                    got['offset_mapping'] = [a + [(0, 0)] * (width - len(a)) for a in at]
                return {k: np.array(v).view(Tensor) for k, v in got.items()}

        class Model:
            device = None

            def to(self, device):
                self.device = device
                return self

            def eval(self):
                outer.evaluating = True
                return self

            def parameters(self):
                return [types.SimpleNamespace(dtype=outer.held or outer.asked['model']['dtype'])]

            def __call__(self, input_ids, attention_mask):
                assert outer.inference and outer.evaluating
                assert input_ids.on == attention_mask.on == self.device
                return types.SimpleNamespace(last_hidden_state=outer.hidden(input_ids, attention_mask).view(Tensor))

        def load(kind, got):
            def from_pretrained(folder, **kw):
                outer.asked[kind] = {'folder': folder, **kw}
                return got()
            return types.SimpleNamespace(from_pretrained=from_pretrained)
        return {
            'torch': types.SimpleNamespace(
                float32='torch.float32', inference_mode=inference_mode, version=types.SimpleNamespace(cuda='13.0'),
                cuda=types.SimpleNamespace(is_available=lambda: bool(outer.card),
                                           get_device_name=lambda i: outer.card)),
            'transformers': types.SimpleNamespace(
                AutoTokenizer=load('tokenizer', Tokenizer), AutoModel=load('model', lambda: (Model(), outer.info)))}

    @contextlib.contextmanager
    def installed(self):
        with patch.dict(sys.modules, self.modules()), patch.dict(os.environ), \
                patch.object(pc.metadata, 'version', pe.VERSIONS['gpu'].__getitem__):
            yield self


class RealEncoderTests(World):
    def load(self, **kw):
        stand = StandIns(**kw)
        installed = stand.installed()
        installed.__enter__()
        self.addCleanup(installed.__exit__, None, None, None)
        return stand, pc.TorchEncoder(self.at)

    rows_ = [{'sentences': [f'{"word " * (k * i % 7)}sentence {k} {i}.' for i in range(1 + k % 4)]} for k in range(45)]

    def test_each_arms_pooling_and_batches(self):
        for arm in pc.ARMS:
            with self.subTest(arm=arm):
                stand, enc = self.load()
                items = pc.inputs(arm, self.rows_)
                V, cut = enc.encode(arm, items)
                want = []
                for item in items:
                    words = item.text.split()
                    ids = [0, *(stand.word(w) for w in words), 2]
                    hidden = stand.hidden([ids], [[1] * len(ids)])[0].astype(float)
                    if arm in 'SP':
                        want.append(hidden[0])
                        continue
                    at = 1
                    for a, b in item.spans:
                        size = len(item.text[a:b].split())
                        want.append(hidden[at:at + size].mean(0))
                        at += size
                    self.assertEqual(at, len(ids) - 1)
                np.testing.assert_allclose(V, want, rtol=1e-5, atol=1e-5)
                self.assertEqual(cut, 0)
                texts = [i.text for i in items]
                self.assertEqual(stand.batches, [texts[k:k + 32] for k in range(0, len(texts), 32)])

    def test_the_model_is_loaded_as_the_freeze_says(self):
        stand, enc = self.load()
        folder = str(self.at.model)
        self.assertEqual(stand.asked['tokenizer'], {
            'folder': folder, 'local_files_only': True, 'trust_remote_code': False, 'padding_side': 'right',
            'truncation_side': 'right'})
        self.assertEqual(stand.asked['model'], {
            'folder': folder, 'local_files_only': True, 'trust_remote_code': False, 'use_safetensors': False,
            'dtype': 'torch.float32', 'attn_implementation': 'sdpa', 'output_loading_info': True})
        self.assertEqual(enc.environment, {'device': pe.CARD, 'number_format': 'float32', 'cuda': '13.0',
                                           'versions': pe.VERSIONS['gpu']})
        self.assertEqual((enc.model.device, os.environ['HF_HUB_OFFLINE'], os.environ['TRANSFORMERS_OFFLINE']),
                         ('cuda', '1', '1'))
        self.assertEqual(self.load(held='torch.float16')[1].environment['number_format'], 'float16')
        enc = self.load(card=None)[1]
        self.assertEqual((enc.environment['device'], enc.model.device), ('cpu', 'cpu'))

    def test_wrong_weights_refuse(self):
        for kind in ('missing_keys', 'unexpected_keys', 'mismatched_keys'):
            with self.subTest(kind=kind):
                self.refuses('do not fit', self.load, info={'missing_keys': set(), kind: {'layer.1'}})

    def test_inputs_over_the_limit_are_cut_at_the_end_and_counted(self):
        with patch.object(pc, 'MAX_TOKENS', 6):  # the first token, four words and the end token
            enc = self.load()[1]
            items = pc.inputs('S', [{'sentences': ['a b c d', 'a b c d e', 'a b c d y z', 'a']}])
            V, cut = enc.encode('S', items)
            self.assertEqual(cut, 2)
            np.testing.assert_allclose(V[1:3], V[[0, 0]], rtol=1e-6)  # what is left is the beginning
            V, cut = enc.encode('L', pc.inputs('L', [{'sentences': ['a b c', 'd e']}]))
            self.assertEqual((cut, len(V)), (1, 2))
            self.refuses('no token', enc.encode, 'L', pc.inputs('L', [{'sentences': ['a b c d', 'e']}]))

    def test_every_repository_file_that_runs_is_pinned(self):
        """The real encoder class runs, over invented libraries; only the model and the card are missing."""
        used, functions = set(), set()
        watch, tool = sys.monitoring, 4

        def started(code, offset):
            used.add(code.co_filename)
            functions.add(code.co_qualname)
            return watch.DISABLE  # each function is reported once
        with StandIns().installed():
            texts = [t for triple in pe.INVENTED for t in triple]
            alone = pc.TorchEncoder(self.at).encode('S', pc.inputs('S', [{'sentences': texts}]))[0]
            pc.freeze(self.at, reference=lambda at, asked: pe.unit(alone)[0])
            watch.use_tool_id(tool, 'files that run')
            watch.register_callback(tool, watch.events.PY_START, started)
            watch.restart_events()
            watch.set_events(tool, watch.events.PY_START)
            try:
                pc.encode(self.at, **MERGED)
                pc.evaluate(self.at, **MERGED)
            finally:
                watch.set_events(tool, 0)
                watch.free_tool_id(tool)
        ran = {f for f in repository_files(used) if not f.startswith('tests/')}
        self.assertLessEqual({'TorchEncoder.encode', 'mean_over', 'build_prefixed_text', 'minimise', 'arm_a', 'kappa'},
                             functions)
        self.assertEqual(ran - set(pc.code_hashes()), set())
        # what makes the ONNX vectors in ``freeze``, and the definition of late chunking, are pinned as well
        self.assertLessEqual({'experiments/epistemic_corpus.py', 'service/candidates.py', 'service/embedder.py',
                              'service/normalize.py', 'service/vectors.py', 'experiments/arms/late_chunking.py'},
                             set(pc.code_hashes()))


class CommandTests(World):
    def test_the_command_line(self):
        where = [x for f in pc.Paths._fields for x in (f'--{f}', str(getattr(self.at, f)))]
        self.freeze()
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            self.assertEqual(pc.main(['count', *where]), 0)
            self.assertEqual(pc.main(['verify-freeze', *where]), 0)
        for words in WORDS.values():
            self.assertNotIn(words, shown.getvalue())
        self.refuses('origin/main', pc.main, ['evaluate', *where])
        self.refuses('origin/main', pc.main, ['encode', *where])
        (self.at.out / 'encode').mkdir()
        self.refuses('step 2', pc.main, ['verify-freeze', *where])
        with contextlib.redirect_stdout(shown):
            self.assertEqual(pc.main(['verify-freeze', '--allow-step2-outputs', *where]), 0)

    def test_importing_loads_no_model_library(self):
        code = "import sys, experiments.public_context; print('torch' in sys.modules, 'onnxruntime' in sys.modules)"
        got = subprocess.run([sys.executable, '-c', code], cwd=pc.REPO, capture_output=True, text=True, check=True,
                             env={**os.environ, 'PYTHONPATH': str(pc.REPO), 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(got.stdout.split(), ['False', 'False'])


if __name__ == '__main__':
    unittest.main()
