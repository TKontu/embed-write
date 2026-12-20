"""BM-09 (R313/A625): late chunking with the place in the abstract held equal, on invented abstracts and vectors only."""
import contextlib
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments import public_context as pc
from experiments import public_encoders as pe
from experiments import public_place as pp
from experiments import public_roles as pr
from experiments import public_roles_fit
from experiments import public_transforms as pt
from tests import test_public_context as bm07
from tests import test_public_transforms as bm08
from tests.test_public_checkers import repository_files

ROLES, MERGED, ENVIRONMENT, rng = bm07.ROLES, bm07.MERGED, bm08.ENVIRONMENT, bm07.rng
BETTER, NO_BETTER, UNDECIDED = ('better also at the same place', 'no better at the same place', 'not decided')
ARMS = ('S', 'L', 'M', "S'", "L'", "M'", 'S tenth', 'L tenth')
READ = "L' minus S'"
BESIDE = ("S' minus S", "L' minus L", "S' minus L", "L' minus M'", "M' minus S'", 'L tenth minus S tenth')


class World(bm08.World):
    """BM-07's invented world with its folder finished, and BM-09's paths beside it."""

    def setUp(self):
        super().setUp()
        self.here = pp.Paths(data=self.bm07.data, out=self.bm07.data / 'bm09', vectors=self.bm07.out,
                             record=self.bm07.record.with_name('public_place.json'))
        self.target = self.here.out / 'results.json'

    def evaluated(self):
        pp.freeze(self.here)
        return pp.evaluate(self.here, **MERGED)

    def once_more(self):
        self.here.out.mkdir(exist_ok=True)
        return pp._evaluate(self.here, 'x', self.target)


# --- the row's constants ------------------------------------------------------------------------------------------

class PinTests(unittest.TestCase):
    def test_the_rows_arms_pools_and_bars(self):
        self.assertEqual(pp.SOURCES, ('S', 'L', 'M'))
        self.assertEqual(pp.POOLS, {'whole': 1, 'fifth': 5, 'tenth': 10})
        self.assertEqual(pp.ARMS, {'S': ('S', 'whole'), 'L': ('L', 'whole'), 'M': ('M', 'whole'),
                                   "S'": ('S', 'fifth'), "L'": ('L', 'fifth'), "M'": ('M', 'fifth'),
                                   'S tenth': ('S', 'tenth'), 'L tenth': ('L', 'tenth')})
        self.assertEqual(tuple(pp.ARMS), ARMS)
        self.assertEqual(' minus '.join(pp.READ), READ)
        self.assertEqual(tuple(' minus '.join(c) for c in pp.BESIDE), BESIDE)
        self.assertEqual((pe.BARS, pe.K, pe.DRAWS), ({'better': 0.03, 'no_better': 0.01}, 5, 2000))
        self.assertEqual(pp.READINGS, (BETTER, NO_BETTER, UNDECIDED))
        self.assertEqual((pp.SAME, pt.DIMS, pt.ENVIRONMENT), (1e-9, 1024, ENVIRONMENT))

    def test_the_seed_is_its_own(self):
        self.assertEqual(pp.SEED, 91000108)
        self.assertNotIn(pp.SEED, {*pr.SEEDS.values(), public_roles_fit.SEED, pe.SEED, pc.SEED, pt.SEED})


# --- the place ----------------------------------------------------------------------------------------------------

def rows_of_lengths(*lengths):
    return [{'abs': a, 'i': i, 'n': n, 'words': 1} for a, n in enumerate(lengths) for i in range(n)]


class PlaceTests(unittest.TestCase):
    def test_a_part_holds_the_places_from_its_lower_edge_up_to_the_next(self):
        rows = rows_of_lengths(*range(1, 41))
        for k in (5, 10):
            got = pp.part_of(rows, k)
            for r, part in zip(rows, got):
                want = [f for f in range(k) if Fraction(f, k) <= Fraction(r['i'], r['n']) < Fraction(f + 1, k)]
                self.assertEqual([part], want, (k, r))

    def test_examples_at_the_edges(self):
        for n, fifths, tenths in ((1, [0], [0]), (2, [0, 2], [0, 5]), (3, [0, 1, 3], [0, 3, 6]),
                                  (5, [0, 1, 2, 3, 4], [0, 2, 4, 6, 8]),
                                  (6, [0, 0, 1, 2, 3, 4], [0, 1, 3, 5, 6, 8]),
                                  (10, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], list(range(10))),
                                  (11, [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4], [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])):
            with self.subTest(n=n):
                self.assertEqual(pp.part_of(rows_of_lengths(n), 5).tolist(), fifths)
                self.assertEqual(pp.part_of(rows_of_lengths(n), 10).tolist(), tenths)

    def test_the_fifth_is_bm07s_column_and_the_whole_pool_is_one_part(self):
        rows = rows_of_lengths(*range(1, 33))
        self.assertEqual(pp.part_of(rows, 5).tolist(), pr.arm_a(rows, rows)[0][:, 20:25].argmax(1).tolist())
        self.assertEqual(set(pp.part_of(rows, 1).tolist()), {0})

    def test_the_relative_place_is_what_the_fifth_cuts(self):
        self.assertEqual(pp.place_of(rows_of_lengths(1, 4)).tolist(), [0, 0, 0.25, 0.5, 0.75])

    def test_the_mean_distance_in_relative_place(self):
        near = np.array([[0, 1, 2, 3, 3], [3, 3, 3, 3, 0]])
        got = pp.mean_distance(near, np.array([0, 0.25, 0.5, 0.75]), np.array([0.5, 0.0]))
        self.assertAlmostEqual(got, (0.5 + 0.25 + 0 + 0.25 + 0.25 + 4 * 0.75 + 0) / 10, places=15)


# --- the control --------------------------------------------------------------------------------------------------

def plain_search(Q, P, read_part, pool_part):
    """The control written from the row: of the pool sentences in the same part, the five nearest, earlier first."""
    got = []
    for q, mine in zip(Q, read_part):
        allowed = [j for j in range(len(P)) if pool_part[j] == mine]
        cosine = {j: round(math.fsum(a * b for a, b in zip(q, P[j])), 12) for j in allowed}
        got.append(sorted(allowed, key=lambda j: (-cosine[j], j))[:5])
    return got


class ControlTests(unittest.TestCase):
    def test_equals_a_plain_loop(self):
        for seed in range(4):
            r = rng('control', seed)
            Q, P = (pe.unit(r.normal(size=(n, 4)))[0] for n in (40, 90))
            read_part, pool_part = r.integers(0, 5, 40), r.permutation(np.arange(90) % 5)
            got = pp.held_neighbours(Q, P, read_part, pool_part)
            self.assertEqual(got.tolist(), plain_search(Q, P, read_part, pool_part))
            self.assertTrue((pool_part[got] == read_part[:, None]).all())

    def test_ties_inside_a_part_go_to_the_earlier_sentence(self):
        r = rng('ties')
        P = np.eye(3)[r.integers(0, 3, 80)]  # many equal cosines in every part
        Q = pe.unit(np.array([[1.0, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 1, 1], [0, 0, -1]]))[0]
        pool_part = r.permutation(np.arange(80) % 4)
        for part in range(4):
            read_part = np.full(6, part)
            got = pp.held_neighbours(Q, P, read_part, pool_part)
            self.assertEqual(got.tolist(), plain_search(Q, P, read_part, pool_part))
            # a vector of zero has five cosines of 0: the first five of its part
            self.assertEqual(got[3].tolist(), np.flatnonzero(pool_part == part)[:5].tolist())

    def test_a_part_gives_the_order_and_ties_of_bm06_on_that_part(self):
        r = rng('part')
        Q, P = (np.sign(r.normal(size=(n, 3))) / math.sqrt(3) for n in (30, 60))
        read_part, pool_part = np.arange(30) % 3, np.arange(60) % 3
        got = pp.held_neighbours(Q, P, read_part, pool_part)
        for part in range(3):
            inside = np.flatnonzero(pool_part == part)
            self.assertEqual(got[read_part == part].tolist(),
                             inside[pe.neighbours(Q[read_part == part], P[inside])].tolist())
        one = np.zeros(30, int), np.zeros(60, int)
        self.assertEqual(pp.held_neighbours(Q, P, *one).tolist(), pe.neighbours(Q, P).tolist())

    def test_the_nearest_sentence_elsewhere_is_never_taken(self):
        P = np.array([[1.0, 0]] * 5 + [[0.0, 1]] * 5)
        got = pp.held_neighbours(np.array([[1.0, 0]]), P, np.array([1]), np.repeat([0, 1], 5))
        self.assertEqual(got.tolist(), [[5, 6, 7, 8, 9]])

    def test_a_part_with_fewer_than_five_refuses(self):
        P = np.eye(9)
        for few, fine in ((4, False), (5, True)):
            part = np.array([1] * few + [0] * (9 - few))
            if fine:
                pp.held_neighbours(P[:1], P, np.array([1]), part)
            else:
                with self.assertRaises(SystemExit):
                    pp.held_neighbours(P[:1], P, np.array([1]), part)

    def test_the_random_draw_is_the_mean_over_every_draw_of_five(self):
        from itertools import combinations
        pool_part, pool_roles = np.array([0] * 7 + [1] * 6), np.array([0, 0, 1, 2, 2, 2, 4, 3, 3, 3, 1, 1, 0])
        read_part, read_roles = np.array([0, 0, 1, 1, 0]), np.array([2, 3, 3, 4, 0])
        want = []
        for part, role in zip(read_part, read_roles):
            inside = pool_roles[pool_part == part]
            want.append(np.mean([sum(x == role for x in five) for five in combinations(inside, 5)]))
        np.testing.assert_allclose(pp.expected_hits(pool_part, pool_roles, read_part, read_roles), want, rtol=1e-12)


# --- rules --------------------------------------------------------------------------------------------------------

class ReadingTests(unittest.TestCase):
    def test_every_bar(self):
        for diff, low, want in ((0.03, 1e-9, BETTER), (0.03, 0.0, UNDECIDED), (0.03, -1e-9, UNDECIDED),
                                (math.nextafter(0.03, 0), 0.01, UNDECIDED), (math.nextafter(0.03, 1), 0.01, BETTER),
                                (0.5, -0.1, UNDECIDED), (0.01, 0.005, UNDECIDED), (0.01, -0.005, UNDECIDED),
                                (math.nextafter(0.01, 0), 0.005, NO_BETTER), (0.0, -0.1, NO_BETTER),
                                (-0.4, -0.5, NO_BETTER), (0.02, -0.01, UNDECIDED), (0.4, 0.3, BETTER)):
            with self.subTest(diff=diff, low=low):
                self.assertEqual(pp.reading(diff, low), want)

    def test_every_pair_of_numbers_gives_one_reading(self):
        for diff in np.linspace(-0.1, 0.1, 81).tolist():
            for low in np.linspace(-0.1, 0.1, 21).tolist():
                want = BETTER if diff >= 0.03 and low > 0 else NO_BETTER if diff < 0.01 else UNDECIDED
                self.assertEqual(pp.reading(diff, low), want)

    def test_refuses_what_is_not_a_number(self):
        for bad in (math.nan, math.inf, -math.inf, None, True):
            for pair in ((bad, 0.1), (0.1, bad), (-0.1, bad)):
                with self.subTest(pair=pair), self.assertRaises(SystemExit):
                    pp.reading(*pair)

    def test_what_follows_from_each_reading(self):
        self.assertEqual(set(pp.CONSEQUENCES), {BETTER, NO_BETTER, UNDECIDED})
        for reading, words in ((BETTER, ('measured first, for examples only, on our own roles', 'with G-03')),
                               (NO_BETTER, ("leaves the list of G-03.2 for BGE-M3",)),
                               (UNDECIDED, ('undecided', 'without a new row'))):
            for some in words:
                self.assertIn(some, pp.CONSEQUENCES[reading])

    def test_draws_are_over_whole_abstracts(self):
        idx = np.random.default_rng(91000108).integers(0, 7, (2000, 7))
        self.assertEqual(pp.draw_weights(7).tolist(), [np.bincount(row, minlength=7).tolist() for row in idx])


# --- freeze -------------------------------------------------------------------------------------------------------

class FreezeTests(World):
    def test_count_gives_the_shapes_and_the_sizes_of_the_parts(self):
        got = pp.count(self.here)
        n = {s: sum(len(r['sentences']) for r in rows) for s, rows in self.rows.items()}
        self.assertEqual(got['vectors'], {a: {s: [n[s], 12] for s in pr.SPLITS} for a in 'SLM'})
        self.assertEqual(got['inputs'], pe.count(self.bm07)['inputs'])
        self.assertEqual(got['inputs']['left_out_of_the_pool'], 1)
        gone = {t for s in ('dev', 'test') for r in self.rows[s] for t in r['sentences']}
        for name, k in (('fifth', 5), ('tenth', 10)):
            want = {side: [0] * k for side in ('train', 'pool', 'read')}
            for s, rows in self.rows.items():
                for r in rows:
                    for i, t in enumerate(r['sentences']):
                        part = k * i // len(r['sentences'])
                        want['train' if s == 'train' else 'read'][part] += 1
                        want['pool'][part] += s == 'train' and t not in gone
            self.assertEqual(got['parts'][name], want)
        with patch.object(pt, 'DIMS', 13):
            self.refuses('dimensions', pp.count, self.here)

    def test_another_number_of_dimensions_in_any_one_arm_refuses(self):
        real = pc.load_vectors
        for arm in 'SLM':
            def narrow(at, digest, rows):
                V, done = real(at, digest, rows)
                V[arm]['test'] = V[arm]['test'][:, :-1]
                return V, done
            with self.subTest(arm=arm), patch.object(pc, 'load_vectors', narrow):
                self.refuses('dimensions', pp.count, self.here)

    def test_the_fifths_of_the_pool_itself_need_five(self):
        counted = pp.count(self.here)
        for least in (4, 5):
            held = json.loads(json.dumps(counted))
            held['parts']['fifth'].update(train=[99] * 5, read=[0] * 5, pool=[99, 99, least, 99, 99])
            with self.subTest(least=least), patch.object(pp, 'count', lambda at: held):
                if least < 5:
                    self.refuses('fewer than 5', pp.freeze, self.here)
                else:
                    pp.freeze(self.here)

    def test_verify_gives_ok_and_the_record_carries_the_freeze(self):
        pp.freeze(self.here)
        self.assertTrue(pp.verify_freeze(self.here)['ok'])
        self.assertEqual([p.name for p in self.here.out.iterdir()], ['freeze.json'])
        record = json.loads(self.here.record.read_text())
        self.assertEqual(record['freeze_sha256'], pr.sha256(self.here.out / 'freeze.json'))
        self.assertEqual((record['status'], record['row'], record['decision']), ('frozen', 'BM-09', 'D-160'))
        self.assertEqual((record['neighbours_computed_on_the_dataset'], record['gpu_runs']), (0, 0))
        self.assertEqual((record['seed'], record['draws'], record['k'], record['bars']), (91000108, 2000, 5, pe.BARS))
        self.assertEqual(record['contrasts'], {'read': ["L'", "S'"], 'beside': [c.split(' minus ') for c in BESIDE]})
        pinned = record['vectors']['sha256']
        self.assertEqual(pinned, {f: pr.sha256(self.bm07.out / f) for f in pinned})
        blocks = {f'encode/{p.name}' for a in 'SLM' for p in (self.bm07.out / 'encode').glob(f'{a}-*.npz')}
        self.assertGreaterEqual(len(blocks), 9)
        self.assertEqual(set(pinned), {'freeze.json', 'results.json', 'encode/done.json', *blocks})

    def test_the_step_2_commands(self):
        pp.freeze(self.here)
        commands = json.loads(self.here.record.read_text())['step2_commands']
        self.assertEqual(set(commands), {'verify_freeze', 'evaluate'})
        for name, claim in (('verify_freeze', 'cpu:2'), ('evaluate', 'cpu:4')):
            words = shlex.split(commands[name])
            self.assertEqual([words[i + 1] for i, w in enumerate(words[:words.index('--')]) if w == '-c'], [claim])
            self.assertTrue(words[words.index('-n') + 1].startswith('embed-write BM-09'))
            for lib in ('OPENBLAS', 'OMP', 'MKL'):
                self.assertIn(f'{lib}_NUM_THREADS={claim[-1]}', words)
            self.assertIn(pe.CPU_PYTHON, words)
            at = words.index('experiments.public_place')
            self.assertEqual(words[at + 1:], [name.replace('_', '-'), *(
                x for f in pp.Paths._fields for x in (f'--{f}', str(getattr(self.here, f))))])

    def test_a_changed_byte_in_any_pinned_file_refuses(self):
        pp.freeze(self.here)
        source = self.bm07.out
        blocks = [p for a in 'SLMP' for p in (source / 'encode').glob(f'{a}-*.npz')]  # P through BM-07's loader
        for path in (*(self.here.data / f'{s}.jsonl' for s in pr.SPLITS), source / 'freeze.json',
                     source / 'results.json', source / 'encode' / 'done.json', *blocks,
                     self.here.out / 'freeze.json', self.here.record):
            with self.subTest(path=path.name):
                held = path.read_bytes()
                path.write_bytes(held + b' ')
                for call in (pp.verify_freeze, lambda at: pp.evaluate(at, **MERGED)):
                    with self.assertRaises(SystemExit):
                        call(self.here)
                path.unlink()
                with self.assertRaises((SystemExit, FileNotFoundError)):
                    pp.verify_freeze(self.here)
                path.write_bytes(held)
        self.assertFalse(self.target.exists())
        pp.verify_freeze(self.here)

    def test_a_changed_byte_in_any_pinned_code_file_refuses(self):
        pp.freeze(self.here)
        real, files = pr.sha256, list(pp.code_hashes())
        for changed in files:
            def sha(path):
                return '0' * 64 if str(path).endswith(changed) else real(path)
            with self.subTest(file=changed), patch.object(pr, 'sha256', sha):
                self.refuses('code file', pp.verify_freeze, self.here)

    def test_a_changed_rule_refuses(self):
        pp.freeze(self.here)
        for where, name, value, key in (
                (pp, 'SEED', 1, 'seed'), (pp, 'POOLS', {**pp.POOLS, 'tenth': 8}, 'pools'),
                (pp, 'ARMS', {'S': ('S', 'whole')}, 'arms'), (pp, 'READ', ('L', 'S'), 'contrasts'),
                (pp, 'BESIDE', (), 'contrasts'), (pp, 'SAME', 1.0, 'tolerance'), (pp, 'CHOICES', {}, 'choices'),
                (pp, 'RULES', {}, 'rules'), (pt, 'ENVIRONMENT', {}, 'environment'), (pe, 'DRAWS', 9, 'draws'),
                (pe, 'K', 3, "'k'"), (pe, 'BARS', {**pe.BARS, 'better': 0.02}, 'bars')):
            with self.subTest(name=name), patch.object(where, name, value):
                self.refuses(key, pp.verify_freeze, self.here)

    def test_the_freeze_stands_once_step_2_began(self):
        pp.freeze(self.here)
        pp.freeze(self.here)
        self.target.write_text('{}')
        self.refuses('step 2', pp.freeze, self.here)
        self.refuses('step 2', pp.verify_freeze, self.here)
        self.assertTrue(pp.verify_freeze(self.here, allow_step2=True)['ok'])
        self.target.unlink()
        (self.here.out / 'stray.txt').write_text('x')
        self.refuses('unknown', pp.verify_freeze, self.here)

    def test_no_freeze_on_an_unfinished_run_of_bm07(self):
        for name in ('results.json', 'encode/done.json'):
            path = self.bm07.out / name
            held = path.read_bytes()
            path.unlink()
            with self.subTest(name=name), self.assertRaises(SystemExit):
                pp.freeze(self.here)
            path.write_bytes(held)
        block = self.bm07.out / 'encode' / 'L-dev-000.npz'
        block.write_bytes(block.read_bytes() + b' ')
        self.refuses('changed since it was encoded', pp.freeze, self.here)
        self.assertFalse(self.here.record.exists())

    def test_step_1_does_no_arithmetic_on_the_vectors_and_does_not_open_the_results(self):
        """D-034: count, freeze and verify-freeze read hashes, shapes, counts and the sizes of the parts."""
        def touched(*args, **kw):
            raise AssertionError('a vector or a result was used')
        real = pe._load_json

        def load(path):
            self.assertNotEqual(Path(path).name, 'results.json')
            return real(path)
        names = [(pe, 'unit'), (pe, 'neighbours'), (pe, 'hits'), (pr, 'centre'), (np.linalg, 'norm'),
                 (pp, 'held_neighbours'), (pp, 'expected_hits'), (pp, 'bm07_figures')]
        with contextlib.ExitStack() as held:
            held.enter_context(patch.object(pe, '_load_json', load))
            for where, name in names:
                held.enter_context(patch.object(where, name, touched))
            pp.count(self.here)
            pp.freeze(self.here)
            pp.verify_freeze(self.here)

    def test_the_files_beside_stay_untouched(self):
        for name in ('bm04', 'bm06', 'bm08'):
            (self.here.data / name).mkdir(exist_ok=True)
            (self.here.data / name / 'results.json').write_text(name)

        def others():
            return {str(p): p.read_bytes() for p in self.here.data.rglob('*') if p.is_file() and
                    not p.is_relative_to(self.here.out)}
        before = others()
        self.evaluated()
        self.assertEqual(others(), before)
        self.assertEqual({p.name for p in self.here.out.iterdir()}, {'freeze.json', 'results.json'})


class ShortPartTests(World):
    """Only one train abstract reaches the last fifth, so that fifth of the pool has one sentence."""
    name = 'short part'

    def invent(self):
        rows = super().invent()
        for r in rows['train'][1:]:
            for k in r:
                r[k] = r[k][:3]
        rows['train'][0] = bm07.abstracts('train', 3)[2] | {'confs': [1.0] * 5}
        return rows

    def test_freeze_refuses_a_fifth_with_fewer_than_five(self):
        self.assertEqual(pp.count(self.here)['parts']['fifth']['pool'][4], 1)
        self.refuses('fewer than 5', pp.freeze, self.here)
        self.assertFalse(self.here.record.exists())
        self.assertFalse((self.here.out / 'freeze.json').exists())


# --- evaluate, against a reference written from the row -----------------------------------------------------------

def reference(rows, one) -> dict:
    """What ``evaluate`` has to give, in plain loops. ``one(arm, text, context)`` is BM-07's encoder; no function of
    the module is used."""
    def items(s):
        got = []
        for a, r in enumerate(rows[s]):
            n = len(r['labels'])
            for i, (t, lab) in enumerate(zip(r['sentences'], r['labels'])):
                around = ' '.join(r['sentences'][:i] + ['']) + ' '.join([''] + r['sentences'][i + 1:])
                got.append({'text': t, 'role': lab, 'home': (s, a), 'i': i, 'n': n, 'around': around})
        return got
    train, read = items('train'), items('dev') + items('test')
    texts = {x['text'] for x in read}
    pool = [j for j, x in enumerate(train) if x['text'] not in texts]
    groups = [(s, a) for s in ('dev', 'test') for a in range(len(rows[s]))]
    drawn = np.random.default_rng(91000108).integers(0, len(groups), (2000, len(groups)))
    weight = np.array([[list(row).count(g) for g in range(len(groups))] for row in drawn])[
        :, [groups.index(x['home']) for x in read]]
    parts = {'all': [True] * len(read), **{s: [x['home'][0] == s for x in read] for s in ('dev', 'test')}}
    parts = {p: np.array(m) for p, m in parts.items()}

    def vectors(arm, side):
        raw = [bm07.length_one(np.float32(one(arm, x['text'], x['around'] if arm == 'L' else ''))) for x in side]
        homes = [x['home'] for x in side]
        return [bm07.length_one(v - np.mean([u for u, h in zip(raw, homes) if h == g], axis=0))
                for v, g in zip(raw, homes)]
    V = {arm: (vectors(arm, train), vectors(arm, read)) for arm in 'SLM'}

    def part(x, k):
        return k * x['i'] // x['n']

    def same_pool(x, k):
        return [j for j in pool if part(train[j], k) == part(x, k)]
    tenths_fit = all(sum(part(train[j], 10) == f for j in pool) >= 5 for f in range(10))

    def figures(hit):
        hit = np.array(hit, float)
        roles = {}
        for lab in ROLES:
            mine = [h for h, x in zip(hit, read) if x['role'] == lab]
            roles[lab] = {'read_sentences': len(mine), 'p_at_5': float(np.mean(mine)) / 5}
        return {'p_at_5': float(hit.mean()) / 5, 'roles': roles,
                'dev_test_apart': {p: float(hit[parts[p]].mean()) / 5 for p in ('dev', 'test')}}
    arms, near, hits = {}, {}, {}
    for name in ARMS:
        arm, k = name[0], 10 if 'tenth' in name else 5 if "'" in name else 1
        if k == 10 and not tenths_fit:
            arms[name] = near[name] = None
            continue
        near[name] = []
        for x, q in zip(read, V[arm][1]):
            allowed = same_pool(x, k)
            cosine = {j: round(float(V[arm][0][j] @ q), 12) for j in allowed}
            near[name].append(sorted(allowed, key=lambda j: (-cosine[j], j))[:5])
        hits[name] = [sum(train[j]['role'] == x['role'] for j in five) for five, x in zip(near[name], read)]
        apart = [abs(x['i'] / x['n'] - train[j]['i'] / train[j]['n']) for five, x in zip(near[name], read)
                 for j in five]
        arms[name] = {**figures(hits[name]), 'mean_distance_in_place': float(np.mean(apart))}
        if k == 1:
            arms[name]['same_fifth'] = float(np.mean([part(train[j], 5) == part(x, 5)
                                                      for five, x in zip(near[name], read) for j in five]))
    random = {}
    for pool_name, k in (('whole', 1), ('fifth', 5), ('tenth', 10)):
        if k == 10 and not tenths_fit:
            random[pool_name] = None
            continue
        chance = []
        for x in read:
            allowed = same_pool(x, k)
            chance.append(5 * sum(train[j]['role'] == x['role'] for j in allowed) / len(allowed))
        random[pool_name] = figures(chance)

    def minus(a, b):
        if arms[a] is None:
            return None

        def one_part(p, have, base):
            d = []
            for w in weight:
                total = int(w[parts[p]].sum())
                if total:
                    d.append(sum(int(n) * (x - z) for n, x, z, m in zip(w, hits[a], hits[b], parts[p]) if m)
                             / (5 * total))
            return {'difference': have - base, 'interval': [float(np.quantile(d, q)) for q in (0.025, 0.975)],
                    'left_out': 2000 - len(d)}
        return {**one_part('all', arms[a]['p_at_5'], arms[b]['p_at_5']),
                'dev_test_apart': {p: one_part(p, *(arms[z]['dev_test_apart'][p] for z in (a, b)))
                                   for p in ('dev', 'test')}}
    read_as = minus("L'", "S'")
    d, low = read_as['difference'], read_as['interval'][0]
    read_as['reading'] = BETTER if d >= 0.03 and low > 0 else NO_BETTER if d < 0.01 else UNDECIDED
    return {
        'read_sentences': len(read), 'read_abstracts': len(groups), 'pool': len(pool),
        'left_out_of_the_pool': len(train) - len(pool), 'arms': arms, 'readings': {READ: read_as},
        'beside': {c: minus(*c.split(' minus ')) for c in BESIDE}, 'random_draw': random,
        'zero_vectors': {a: {'pool': sum(not V[a][0][j].any() for j in pool),
                             'read': sum(not v.any() for v in V[a][1])} for a in 'SLM'},
        'roles_in_the_pool': {name: [{lab: sum(train[j]['role'] == lab and part(train[j], k) == f for j in pool)
                                      for lab in ROLES} for f in range(k)]
                              for name, k in (('whole', 1), ('fifth', 5), ('tenth', 10))},
        'predictions': near}


class PlaceWorld(bm08.WeakWorld, World):
    """BM-08's weak, unequal vectors with abstracts of one sentence, abstracts that centre to nothing and abstracts
    repeated in ``train``. Here two train abstracts are equal too (ties in every arm), and L's vectors carry the place
    (``place``) and the role (``role``) more than S's."""
    name, place, role, seed = 'place', 1.5, 0.0, 2

    def invent(self):
        rows = super().invent()
        rows['train'][33] = json.loads(json.dumps(rows['train'][34]))
        rows['train'][41] = json.loads(json.dumps(rows['train'][34]))
        self.lengths = {(s, str(a)): len(r['labels']) for s, some in rows.items() for a, r in enumerate(some)}
        return rows

    def before_bm07(self):
        super().before_bm07()
        plain = self.kind.one

        def one(encoder, arm, text, context):
            v = plain(encoder, arm, text, context)
            if arm == 'L' and bm07.of_dataset(text) and np.abs(v).max() > 0:
                split, a, i = text.split(' ')[-3:]
                if (split, a) not in (('train', '12'), ('dev', '3')):  # those stay zero once centred
                    size = np.linalg.norm(v) / 4
                    v = v + size * self.place * np.cos(np.pi * int(i) / self.lengths[split, a]) * np.eye(12)[7]
                    v[[w in text for w in bm07.WORDS.values()].index(True)] += size * self.role
            return v
        p = patch.object(self.kind, 'one', one)
        p.start()
        self.addCleanup(p.stop)


class ReferenceTests(PlaceWorld):
    read_as = NO_BETTER
    agrees = bm07.ReferenceTests.agrees

    def test_every_figure_interval_and_reading(self):
        read, real = [], pp.reading
        with patch.object(pp, 'reading', lambda d, low: read.append((d, low)) or real(d, low)):
            got = self.evaluated()
        stored = json.loads(self.target.read_text())
        want = reference(self.rows, self.encoder.one)
        self.agrees(stored, want)
        self.agrees(got, {k: v for k, v in want.items() if k != 'predictions'})
        self.assertNotIn('predictions', got)
        self.assertEqual((set(got['arms']), set(got['beside'])), (set(ARMS), set(BESIDE)))
        self.assertEqual(set(stored['predictions']), set(ARMS))
        contrast = got['readings'][READ]
        self.assertEqual(read, [(contrast['difference'], contrast['interval'][0])])
        self.assertEqual(contrast['reading'], self.read_as)
        self.assertEqual(contrast['consequence'], pp.CONSEQUENCES[self.read_as])
        # the example is worth something: the tenths can be held, the arms differ, some vectors are zero, ties occur
        self.assertIsNotNone(got['arms']['L tenth'])
        self.assertGreaterEqual(len({a['p_at_5'] for a in got['arms'].values()}), 7)
        self.assertGreaterEqual(len({a['mean_distance_in_place'] for a in got['arms'].values()}), 7)
        self.assertGreater(got['arms']['L']['same_fifth'], got['arms']['S']['same_fifth'])
        for a in 'SLM':
            self.assertGreater(min(got['zero_vectors'][a].values()), 0)
        twins = [sum(len(r['labels']) for r in self.rows['train'][:t]) for t in (33, 34, 41)]
        self.assertTrue(any({twins[0] + i, twins[1] + i} <= set(five) for five in stored['predictions']["S'"]
                            for i in range(len(self.rows['train'][34]['labels']))))

    def test_the_reading_uses_unrounded_values(self):
        contrast = self.evaluated()['readings'][READ]
        d = contrast['difference']
        for bar, want in ((d, UNDECIDED), (math.nextafter(d, 1), NO_BETTER)):
            with patch.object(pe, 'BARS', {'better': 9, 'no_better': bar}):
                self.assertEqual(self.once_more()['readings'][READ]['reading'], want)
        if contrast['interval'][0] > 0:
            for bar, want in ((d, BETTER), (math.nextafter(d, 1), UNDECIDED)):
                with patch.object(pe, 'BARS', {'better': bar, 'no_better': -9}):
                    self.assertEqual(self.once_more()['readings'][READ]['reading'], want)


class RoleReferenceTests(ReferenceTests):
    name, place, role, read_as = 'role', 0.5, 4.0, BETTER


class MiddleReferenceTests(ReferenceTests):
    name, place, role, read_as = 'middle', 1.0, 0.2, UNDECIDED


# --- evaluate, the rest -------------------------------------------------------------------------------------------

class FewAbstractsTests(World):
    name = 'few'

    def invent(self):
        return {**super().invent(), 'dev': bm07.abstracts('dev', 3), 'test': bm07.abstracts('test', 2)}

    def test_a_draw_without_a_split_has_no_share_and_is_counted(self):
        got = self.evaluated()
        drawn = np.random.default_rng(91000108).integers(0, 5, (2000, 5))
        contrasts = [got['readings'][READ], *(got['beside'][c] for c in BESIDE[:-1])]
        for split, n in (('dev', int((drawn >= 3).all(1).sum())), ('test', int((drawn < 3).all(1).sum()))):
            self.assertGreater(n, 0)
            for contrast in contrasts:
                self.assertEqual((contrast['dev_test_apart'][split]['left_out'], contrast['left_out']), (n, 0))


class EvaluateTests(World):
    def test_a_full_pass_runs_once_and_shows_no_text(self):
        got = self.evaluated()
        self.assertEqual((got['row'], got['seed'], got['draws']), ('BM-09', 91000108, 2000))
        self.assertEqual(got['freeze_sha256'], pr.sha256(self.here.out / 'freeze.json'))
        self.assertEqual(got['environment'], ENVIRONMENT)
        self.assertEqual(got['same_as_bm07'], {
            'results_sha256': pr.sha256(self.bm07.out / 'results.json'), 'tolerance': 1e-9})
        text = self.target.read_text()
        for words in bm07.WORDS.values():
            self.assertNotIn(words, text)
        self.assertEqual([p.name for p in self.here.out.iterdir() if p.suffix == '.part'], [])
        self.refuses('already', pp.evaluate, self.here, **MERGED)
        self.assertEqual(self.target.read_text(), text)

    def test_a_tenth_with_fewer_than_five_gives_no_figure_for_the_tenths_and_stops_nothing_else(self):
        got = self.evaluated()  # abstracts of at most five sentences leave tenths empty
        self.assertEqual(min(pp.count(self.here)['parts']['tenth']['pool']), 0)
        self.assertIsNone(got['arms']['S tenth'])
        self.assertIsNone(got['arms']['L tenth'])
        self.assertIsNone(got['beside']['L tenth minus S tenth'])
        self.assertIsNone(got['random_draw']['tenth'])
        self.assertIn(got['readings'][READ]['reading'], pp.READINGS)
        self.assertTrue(all(got['arms'][a] for a in ARMS[:6]))

    def test_results_are_whole_or_absent(self):
        pp.freeze(self.here)

        def half(path, data):
            path.with_name(path.name + '.part').write_bytes(data[:9])
            raise RuntimeError('power cut')
        with patch.object(pe, '_write_bytes', half), self.assertRaises(RuntimeError):
            pp.evaluate(self.here, **MERGED)
        self.assertFalse(self.target.exists())

    def test_the_same_draws_for_every_arm(self):
        calls = []
        with patch.object(pp, 'draw_weights', lambda n, _real=pp.draw_weights: calls.append(n) or _real(n)):
            self.evaluated()
        self.assertEqual(calls, [11])

    def test_refuses_figures_that_differ_from_bm07s_before_the_control(self):
        path = self.bm07.out / 'results.json'
        held = json.loads(path.read_text())
        real = pp.held_neighbours

        def whole_only(Q, P, read_part, pool_part):
            self.assertEqual({*read_part.tolist(), *pool_part.tolist()}, {0}, 'the control was computed')
            return real(Q, P, read_part, pool_part)

        def changed(arm, *keys, by):
            theirs = json.loads(json.dumps(held))
            inner = theirs['arms'][arm]
            for k in keys[:-1]:
                inner = inner[k]
            inner[keys[-1]] += by
            return theirs
        last = [('beside', 'same_fifth'), ('beside', 'dev_test_apart', 'test', 'p_at_5'),
                ('beside', 'roles', 'method', 'p_at_5'), ('zero_vectors', 'read')]
        for arm, keys, by in (*((a, ('task2', 'p_at_5'), by) for a in 'SLM' for by in (2e-9, -2e-9)),
                              *(('L', keys, 1) for keys in last)):
            path.write_text(json.dumps(changed(arm, *keys, by=by)))
            pp.freeze(self.here)
            with self.subTest(arm=arm, keys=keys), patch.object(pp, 'held_neighbours', whole_only):
                self.refuses("BM-07's figures", pp.evaluate, self.here, **MERGED)
        for change in ({'row': 'BM-06'}, {'freeze_sha256': '0' * 64}):
            path.write_text(json.dumps({**held, **change}))
            pp.freeze(self.here)
            with self.subTest(change=change):
                self.refuses('not the result', pp.evaluate, self.here, **MERGED)
        self.assertFalse(self.target.exists())
        for change in (changed('M', 'task2', 'p_at_5', by=5e-10), changed('P', 'task2', 'p_at_5', by=1),
                       changed('S', 'task1', 'macro_f1', by=1)):  # within the tolerance, or no figure of this row
            path.write_text(json.dumps(change))
            self.once_more()

    def test_refuses_without_the_merged_record_or_the_frozen_environment(self):
        self.refuses('missing', pp.evaluate, self.here, **MERGED)
        pp.freeze(self.here)
        self.refuses('origin/main', pp.evaluate, self.here, merged=lambda record: False)
        asked = []
        with patch.object(pp, '_evaluate', side_effect=RuntimeError('stop')), self.assertRaises(RuntimeError):
            pp.evaluate(self.here, merged=lambda record: asked.append(record) or True)
        self.assertEqual(asked, [self.here.record])
        for change in ({'numpy': '2.0.0'}, {'threads': ['4', '4', '8']}, {'threads': [None] * 3}):
            with self.subTest(change=change), patch.object(pt, 'environment', lambda: {**ENVIRONMENT, **change}):
                self.refuses('needs', pp.evaluate, self.here, **MERGED)
        with patch.object(pe, '_check_environment', side_effect=SystemExit('refused: needs the card')):
            self.refuses('needs the card', self.once_more)
        self.assertFalse(self.target.exists())

    def test_no_socket_to_another_host(self):
        pp.freeze(self.here)

        def calls(*args, **kw):
            socket.create_connection(('192.0.2.1', 443), timeout=0.01)
        with patch.object(pe, 'neighbours', calls), self.assertRaises(PermissionError):
            pp.evaluate(self.here, **MERGED)

    def test_nothing_is_fitted(self):
        with patch.object(public_roles_fit, 'minimise', side_effect=AssertionError('a fit')):
            self.evaluated()

    def test_every_repository_file_that_runs_is_pinned(self):
        pp.freeze(self.here)
        used, functions = set(), set()
        watch, tool = sys.monitoring, 4

        def started(code, offset):
            used.add(code.co_filename)
            functions.add(code.co_qualname)
            return watch.DISABLE  # each function is reported once
        watch.use_tool_id(tool, 'files that run')
        watch.register_callback(tool, watch.events.PY_START, started)
        watch.restart_events()
        watch.set_events(tool, watch.events.PY_START)
        try:
            pp.evaluate(self.here, **MERGED)
        finally:
            watch.set_events(tool, 0)
            watch.free_tool_id(tool)
        ran = {f for f in repository_files(used) if not f.startswith('tests/')}
        self.assertLessEqual({'held_neighbours', 'neighbours', 'same_figures', 'centre', 'load_vectors',
                              'build_prefixed_text', 'guard_sockets'}, functions)
        self.assertEqual(ran, set(pp.code_hashes()))
        self.assertIn('experiments/public_place.py', ran)


class CommandTests(World):
    def test_the_command_line(self):
        where = [x for f in pp.Paths._fields for x in (f'--{f}', str(getattr(self.here, f)))]
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            for cmd in ('count', 'freeze', 'verify-freeze'):
                self.assertEqual(pp.main([cmd, *where]), 0)
        for words in bm07.WORDS.values():
            self.assertNotIn(words, shown.getvalue())
        self.refuses('origin/main', pp.main, ['evaluate', *where])
        self.target.write_text('{}')
        self.refuses('step 2', pp.main, ['verify-freeze', *where])
        with contextlib.redirect_stdout(shown):
            self.assertEqual(pp.main(['verify-freeze', '--allow-step2-outputs', *where]), 0)

    def test_the_defaults_are_the_production_paths(self):
        self.assertEqual(pp.PRODUCTION[:3], (pr.OUT, pr.OUT / 'bm09', pr.OUT / 'bm07'))
        self.assertEqual(pr.OUT.parts[-3:], ('output', 'public', 'csabstruct'))
        self.assertEqual(pp.PRODUCTION.record, pp.REPO / 'experiments/preregistration/public_place.json')

    def test_importing_loads_no_model_library(self):
        code = "import sys, experiments.public_place; print('torch' in sys.modules, 'onnxruntime' in sys.modules)"
        got = subprocess.run([sys.executable, '-c', code], cwd=pp.REPO, capture_output=True, text=True, check=True,
                             env={**os.environ, 'PYTHONPATH': str(pp.REPO), 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(got.stdout.split(), ['False', 'False'])


if __name__ == '__main__':
    unittest.main()
