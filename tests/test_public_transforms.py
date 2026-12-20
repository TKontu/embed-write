"""BM-08 (R313/A619): whitening, all-but-the-top and fewer dimensions, on invented abstracts and vectors only."""
import contextlib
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
from experiments import public_roles as pr
from experiments import public_roles_fit
from experiments import public_transforms as pt
from experiments.arms.whitening import fit_abtt, fit_whitening
from service.vectors import Level
from tests import test_public_context as bm07
from tests.test_public_checkers import repository_files
from tests.test_public_encoders import newton

ROLES = bm07.ROLES
BETTER, NO_BETTER, UNDECIDED = 'better than the plain vector', 'no better than the plain vector', 'not decided'
KEEPS, LOSES = 'keeps the role', 'loses the role'
UNCONVERGED = 'not decided: the fit did not converge'
MERGED = dict(merged=lambda record: True)
DIMS, KEPT = 12, {'D512': 8, 'D256': 4, 'D128': 2}  # the invented vectors have 12 dimensions
ARMS = ('C', 'W', 'T', 'D512', 'D256', 'D128')
ENVIRONMENT = {'numpy': '2.5.5', 'threads': ['4', '4', '4']}
rng = bm07.rng


def cloud(n=300, d=6, seed='cloud'):
    """Invented vectors with unequal directions and a mean far from zero."""
    r = rng(seed)
    return r.normal(size=(n, d)) @ np.diag(0.5 ** np.arange(d)) @ r.normal(size=(d, d)) + r.normal(size=d) * 3


_BM07 = {}  # the invented BM-07 folder of each kind of world, made once


class World(bm07.World):
    """BM-07's invented world with its folder finished, and BM-08's paths and sizes changed to it."""
    name = 'plain'

    def setUp(self):
        super().setUp()
        self.before_bm07()
        self.bm07 = self.at
        if self.name not in _BM07:
            bm07.World.run_all(self)
            _BM07[self.name] = ({str(p.relative_to(self.bm07.out)): p.read_bytes() for p in self.bm07.out.rglob('*')
                                 if p.is_file()}, self.encoder)
        files, self.encoder = _BM07[self.name]
        (self.bm07.out / 'encode').mkdir(parents=True, exist_ok=True)
        for f, held in files.items():
            (self.bm07.out / f).write_bytes(held)
        self.here = pt.Paths(data=self.bm07.data, out=self.bm07.data / 'bm08', vectors=self.bm07.out,
                             record=self.bm07.record.with_name('public_transforms.json'))
        self.target = self.here.out / 'results.json'
        for name, value in (('DIMS', DIMS), ('KEPT', KEPT), ('environment', lambda: ENVIRONMENT)):
            p = patch.object(pt, name, value)
            p.start()
            self.addCleanup(p.stop)

    def before_bm07(self):
        """A hook for a world that changes the encoder."""

    def evaluated(self):
        pt.freeze(self.here)
        return pt.evaluate(self.here, **MERGED)

    def once_more(self):
        self.here.out.mkdir(exist_ok=True)
        return pt._evaluate(self.here, 'x', self.target)

    def plain(self, split='train'):
        """Arm C of one split or more, from the definition of BM-07."""
        got = []
        for s in (split,) if split == 'train' else ('dev', 'test'):
            rows = pr.rows_of(self.rows[s])
            V = np.concatenate([self.encoder.encode('S', [i])[0] for i in pc.inputs('S', self.rows[s])])
            got.append(pr.centre(pe.unit(V)[0], [r['abs'] for r in rows]))
        return np.concatenate(got)


# --- the row's constants ------------------------------------------------------------------------------------------

class PinTests(unittest.TestCase):
    def test_the_rows_arms_and_bars(self):
        self.assertEqual((pt.DIMS, pt.KEPT), (1024, {'D512': 512, 'D256': 256, 'D128': 128}))
        self.assertEqual((pt.EPS, pt.DIRECTIONS), (1e-6, 2))
        self.assertEqual((pt.EPS, pt.DIRECTIONS), (fit_whitening.__defaults__[0], fit_abtt.__defaults__[0]))
        self.assertEqual(pe.BARS, {'better': 0.03, 'no_better': 0.01})
        self.assertEqual((pt.LARGEST_LOSS, pt.SAME, pt.TIED), (0.03, 1e-9, 1e-12))
        self.assertEqual((pe.L2, public_roles_fit.TOL, public_roles_fit.MAX_ITER, pe.DRAWS, pe.K),
                         (0.01, 1e-5, 20_000, 2000, 5))
        self.assertEqual(pt.READINGS, (BETTER, NO_BETTER, UNDECIDED))
        self.assertEqual(pt.KEPT_READINGS, (KEEPS, LOSES, UNDECIDED))

    def test_the_seed_is_its_own(self):
        self.assertEqual(pt.SEED, 91000107)
        self.assertNotIn(pt.SEED, {*pr.SEEDS.values(), public_roles_fit.SEED, pe.SEED, pc.SEED})

    def test_the_environment_is_read_not_assumed(self):
        with patch.dict(os.environ, {'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '3', 'MKL_NUM_THREADS': '2'}):
            self.assertEqual(pt.environment(), {'numpy': np.__version__, 'threads': ['4', '3', '2']})
            del os.environ['OMP_NUM_THREADS']
            self.assertEqual(pt.environment()['threads'], ['4', None, '2'])
        self.assertEqual(pt.ENVIRONMENT, ENVIRONMENT)
        self.assertEqual(pt.ENVIRONMENT['numpy'], pe.VERSIONS['cpu']['numpy'])


# --- the transforms -----------------------------------------------------------------------------------------------

class TransformTests(unittest.TestCase):
    def setUp(self):
        p = patch.object(pt, 'KEPT', {'D512': 4, 'D256': 3, 'D128': 1})
        p.start()
        self.addCleanup(p.stop)

    def made(self, X):
        mean, values, E = pt.principal(X)
        return mean, values, E, pt.matrices(values, E)

    def test_whitening_and_all_but_the_top_equal_the_arms_module(self):
        for seed in ('a', 'b', 'c'):
            X, new = cloud(seed=seed), cloud(40, seed=seed + ' new')
            mean, _, _, M = self.made(X)
            for arm, fitted in (('W', fit_whitening(X, Level.SENTENCE)), ('T', fit_abtt(X, Level.SENTENCE))):
                with self.subTest(seed=seed, arm=arm):
                    np.testing.assert_allclose(mean, fitted.mean, rtol=0, atol=1e-12)
                    want = list(fitted.apply_batch(new))
                    np.testing.assert_allclose((new - mean) @ M[arm], want, rtol=0, atol=1e-8 * np.abs(want).max())

    def test_whitening_with_directions_that_hold_almost_nothing(self):
        """Variances from far above to far under ``eps``, and one of zero, where ``eps`` decides."""
        r = rng('thin')
        X = r.normal(size=(400, 5)) * [1, 1e-2, 1e-3, 1e-4, 0] @ np.linalg.qr(r.normal(size=(5, 5)))[0]
        mean, values, _, M = self.made(X)
        self.assertLess(values[2], 1e-5)
        np.testing.assert_allclose(M['W'], fit_whitening(X, Level.SENTENCE).matrix, rtol=1e-6, atol=1e-6)

    def test_the_first_components_hold_the_most_variance(self):
        X = cloud()
        mean, values, E, M = self.made(X)
        centred = X - X.mean(0)
        _, s, V = np.linalg.svd(centred, full_matrices=False)
        np.testing.assert_allclose(values, s ** 2 / (len(X) - 1), rtol=1e-9)
        self.assertEqual(values.tolist(), sorted(values, reverse=True))
        for arm, k in (('D512', 4), ('D256', 3), ('D128', 1)):
            self.assertEqual(M[arm].shape, (6, k))
            got = (X - mean) @ M[arm]
            np.testing.assert_allclose(np.abs(got), np.abs(centred @ V[:k].T), atol=1e-9)
            np.testing.assert_allclose(got.var(0, ddof=1), values[:k], rtol=1e-9)
        self.assertEqual(list(M), ['W', 'T', 'D512', 'D256', 'D128'])

    def test_the_sign_of_a_direction_is_fixed(self):
        _, _, E, _ = self.made(cloud())
        np.testing.assert_allclose(E @ E.T, np.eye(6), atol=1e-12)
        for row in E:
            self.assertGreater(row[np.abs(row).argmax()], 0)
        real = np.linalg.eigh

        def turned(C):
            values, V = real(C)
            return values, V * [-1, 1, -1, 1, 1, -1]
        with patch.object(np.linalg, 'eigh', turned):
            self.assertEqual(self.made(cloud())[2].tolist(), E.tolist())

    def test_equal_variances_at_a_cut_refuse_and_elsewhere_do_not(self):
        E = np.eye(6)
        fine = ([6.0, 5, 5 - 1e-9, 4, 3, 2], [7.0, 7, 5, 4, 3, 3], [7.0, 6, 5, 4, 0, 0])
        for values in fine[1:]:
            with patch.object(pt, 'KEPT', {'D512': 4}):
                pt.matrices(np.array(values), E)
        pt.matrices(np.array(fine[0]), E)
        for values in ([5.0, 5, 4, 3, 2, 1], [6.0, 5, 5, 4, 3, 2], [6.0, 5, 4, 4, 3, 2], [6.0, 5, 4, 3, 3, 2],
                       [6.0, 5, 4, 3, 3 - 5e-12, 2], [0.0] * 6):
            with self.subTest(values=values), self.assertRaises(SystemExit) as caught:
                pt.matrices(np.array(values), E)
            self.assertIn('equal variance', str(caught.exception))

    def test_a_variance_under_zero_by_rounding_counts_as_zero(self):
        with patch.object(np.linalg, 'eigh', lambda C: (np.array([-1e-18, 1, 2, 3, 4, 5.0]), np.eye(6))):
            self.assertEqual(pt.principal(cloud())[1].tolist(), [5, 4, 3, 2, 1, 0])

    def test_the_share_of_the_variance(self):
        values = np.array([4.0, 3, 1, 1, 0.5, 0.5])
        self.assertEqual(pt.variance_shares(values), {'T': 0.7, 'D512': 0.9, 'D256': 0.8, 'D128': 0.4})

    def test_a_vector_without_direction_stays_zero_in_every_arm(self):
        V = np.array([[3.0, 4], [1e-3, 0], [2e-5, 0], [5e-6, 0], [0, 0]])
        got, short = pt.directions(V, np.array([False, True, False, False, False]))
        self.assertEqual((got.tolist(), short), ([[0.6, 0.8], [0, 0], [1, 0], [0, 0], [0, 0]], 3))


# --- rules --------------------------------------------------------------------------------------------------------

UP, DOWN = math.inf, -math.inf


class ReadingTests(unittest.TestCase):
    def test_every_bar_for_a_transform(self):
        for diff, low, want in ((0.03, 1e-9, BETTER), (0.03, 0.0, UNDECIDED),
                                (math.nextafter(0.03, 0), 0.01, UNDECIDED), (0.5, -0.1, UNDECIDED),
                                (0.01, 0.005, UNDECIDED), (math.nextafter(0.01, 0), 0.005, NO_BETTER),
                                (0.0, -0.1, NO_BETTER), (-0.4, -0.5, NO_BETTER), (0.02, -0.01, UNDECIDED)):
            with self.subTest(diff=diff, low=low):
                self.assertEqual(pt.reading(diff, [low, 0.9]), want)

    def test_every_bar_for_fewer_dimensions(self):
        above, under = math.nextafter(-0.03, UP), math.nextafter(-0.03, DOWN)
        for diff, low, high, want in (
                (0.0, above, 0.02, KEEPS), (0.0, -0.03, 0.02, UNDECIDED), (0.0, under, 0.02, UNDECIDED),
                (-0.02, -0.029, -0.01, KEEPS), (0.2, 0.1, 0.3, KEEPS),
                (-0.03, -0.05, -1e-9, LOSES), (-0.03, -0.05, 0.0, UNDECIDED), (above, -0.05, -0.01, UNDECIDED),
                (under, -0.05, -0.01, LOSES), (-0.4, -0.5, -0.3, LOSES), (-0.4, -0.9, 0.1, UNDECIDED),
                (-0.03, -0.03, -0.01, LOSES),
                (-0.031, -0.029, -0.01, KEEPS)):  # both hold: the order of the row decides
            with self.subTest(diff=diff, low=low, high=high):
                self.assertEqual(pt.kept_reading(diff, [low, high]), want)

    def test_a_fit_that_did_not_converge_comes_first(self):
        for diff, interval in ((0.5, [0.4, 0.6]), (-0.5, [-0.6, -0.4]), (0.02, [-0.1, 0.1])):
            self.assertEqual(pt.reading(diff, interval, converged=False), UNCONVERGED)
            self.assertEqual(pt.kept_reading(diff, interval, converged=False), UNCONVERGED)

    def test_refuses_what_is_not_a_number(self):
        for bad in (math.nan, math.inf, None, True):
            for read in (pt.reading, pt.kept_reading):
                for diff, low, high in ((bad, 0.1, 0.2), (0.1, bad, 0.2)) + (((0.1, 0.1, bad),) * (read is
                                                                                                  pt.kept_reading)):
                    for converged in (True, False):
                        with self.subTest(bad=bad, read=read), self.assertRaises(SystemExit):
                            read(diff, [low, high], converged)

    def test_consequence_covers_every_pair(self):
        first, leaves, stays = pt.CONSEQUENCES
        self.assertIn('measured first on our own roles', first)
        self.assertIn('leaves the list of G-03.2 for BGE-M3', leaves)
        self.assertIn('undecided', stays)
        for one in (BETTER, NO_BETTER, UNDECIDED, UNCONVERGED):
            for two in (BETTER, NO_BETTER, UNDECIDED):
                want = first if one == two == BETTER else leaves if one == two == NO_BETTER else stays
                with self.subTest(one=one, two=two):
                    self.assertEqual(pt.consequence(one, two), want)
        for pair in (('good', BETTER), (BETTER, KEEPS), (KEEPS, KEEPS), (BETTER, UNCONVERGED)):
            with self.subTest(pair=pair), self.assertRaises(SystemExit):
                pt.consequence(*pair)

    def test_the_smallest_that_keeps_the_role_on_both_tasks(self):
        yes, no, half = (KEEPS, KEEPS), (LOSES, LOSES), (KEEPS, UNDECIDED)
        for a, b, c, want in ((yes, yes, yes, 'D128'), (yes, yes, no, 'D256'), (yes, half, half[::-1], 'D512'),
                              (no, no, yes, 'D128'), (no, half, (UNCONVERGED, KEEPS), None), (half, yes, no, 'D256')):
            with self.subTest(a=a, b=b, c=c):
                self.assertEqual(pt.smallest_kept({'D512': a, 'D256': b, 'D128': c}), want)
                self.assertEqual(pt.smallest_kept({'D128': c, 'D512': a, 'D256': b}), want)
        for bad in ((KEEPS, UNCONVERGED), (BETTER, KEEPS), (KEEPS, 'good')):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                pt.smallest_kept({'D512': bad})

    def test_draws_are_over_whole_abstracts(self):
        idx = np.random.default_rng(91000107).integers(0, 7, (2000, 7))
        self.assertEqual(pt.draw_weights(7).tolist(), [np.bincount(row, minlength=7).tolist() for row in idx])


class SameTests(unittest.TestCase):
    mine = {'fit': {'converged': True, 'iterations': 9}, 'zero_vectors': {'pool': 1},
            'task1': {'macro_f1': 0.5, 'kappa': 0.25}, 'beside': {'roles': {'other': {'p_at_5': None, 'f1': 0.5}},
                                                                  'fit': {'converged': False, 'objective': 1.0}}}

    def changed(self, *path, value):
        got = json.loads(json.dumps(self.mine))
        inner = got
        for k in path[:-1]:
            inner = inner[k]
        inner[path[-1]] = value
        return got

    def test_equal_within_the_tolerance(self):
        pt.same_figures(self.mine, self.mine)
        for path, value in ((('task1', 'kappa'), 0.25 + 9e-10), (('fit', 'iterations'), 10),
                            (('beside', 'fit', 'objective'), 2.0)):
            pt.same_figures(self.mine, self.changed(*path, value=value))

    def test_anything_else_refuses(self):
        for path, value in ((('task1', 'kappa'), 0.25 + 2e-9), (('task1', 'kappa'), 0.25 - 2e-9),
                            (('task1', 'kappa'), None), (('task1', 'kappa'), math.nan), (('zero_vectors', 'pool'), 2),
                            (('beside', 'roles', 'other', 'p_at_5'), 0.0), (('fit', 'converged'), False),
                            (('beside', 'fit', 'converged'), True), (('task1', 'more'), 0.1), (('task1',), {})):
            for a, b in ((self.mine, self.changed(*path, value=value)), (self.changed(*path, value=value), self.mine)):
                with self.subTest(path=path, value=value), self.assertRaises(SystemExit) as caught:
                    pt.same_figures(a, b)
                self.assertIn('BM-07', str(caught.exception))


# --- freeze -------------------------------------------------------------------------------------------------------

class FreezeTests(World):
    def test_count_gives_bm07s_counts_and_the_shape_of_the_vectors(self):
        got = pt.count(self.here)
        n = {s: sum(len(r['sentences']) for r in rows) for s, rows in self.rows.items()}
        self.assertEqual(got['vectors'], {s: [n[s], 12] for s in pr.SPLITS})
        self.assertEqual(got['inputs'], pe.count(self.bm07)['inputs'])
        with patch.object(pt, 'DIMS', 13):
            self.refuses('dimensions', pt.count, self.here)

    def test_verify_gives_ok_and_the_record_carries_the_freeze(self):
        pt.freeze(self.here)
        got = pt.verify_freeze(self.here)
        self.assertTrue(got['ok'])
        self.assertEqual([p.name for p in self.here.out.iterdir()], ['freeze.json'])
        record = json.loads(self.here.record.read_text())
        self.assertEqual(record['freeze_sha256'], pr.sha256(self.here.out / 'freeze.json'))
        self.assertEqual((record['status'], record['row'], record['decision']), ('frozen', 'BM-08', 'D-158'))
        self.assertEqual((record['transforms_fitted_on_the_dataset'], record['gpu_runs']), (0, 0))
        self.assertEqual((record['seed'], record['eps'], record['directions'], record['kept']),
                         (91000107, 1e-6, 2, KEPT))
        pinned = record['vectors']['sha256']
        self.assertEqual(pinned, {f: pr.sha256(self.bm07.out / f) for f in pinned})
        blocks = {f'encode/{p.name}' for p in (self.bm07.out / 'encode').glob('S-*.npz')}
        self.assertGreaterEqual(len(blocks), 3)
        self.assertEqual(set(pinned), {'freeze.json', 'results.json', 'encode/done.json', *blocks})

    def test_the_step_2_commands(self):
        pt.freeze(self.here)
        commands = json.loads(self.here.record.read_text())['step2_commands']
        self.assertEqual(set(commands), {'verify_freeze', 'evaluate'})
        for name, claim in (('verify_freeze', 'cpu:2'), ('evaluate', 'cpu:4')):
            words = shlex.split(commands[name])
            self.assertEqual([words[i + 1] for i, w in enumerate(words[:words.index('--')]) if w == '-c'], [claim])
            self.assertTrue(words[words.index('-n') + 1].startswith('embed-write BM-08'))
            for lib in ('OPENBLAS', 'OMP', 'MKL'):
                self.assertIn(f'{lib}_NUM_THREADS={claim[-1]}', words)
            self.assertIn(pe.CPU_PYTHON, words)
            at = words.index('experiments.public_transforms')
            self.assertEqual(words[at + 1:], [name.replace('_', '-'), *(
                x for f in pt.Paths._fields for x in (f'--{f}', str(getattr(self.here, f))))])

    def test_a_changed_byte_in_any_pinned_file_refuses(self):
        pt.freeze(self.here)
        source = self.bm07.out
        for path in (*(self.here.data / f'{s}.jsonl' for s in pr.SPLITS), source / 'freeze.json',
                     source / 'results.json', source / 'encode' / 'done.json', *(source / 'encode').glob('S-*.npz'),
                     self.here.out / 'freeze.json', self.here.record):
            with self.subTest(path=path.name):
                held = path.read_bytes()
                path.write_bytes(held + b' ')
                for call in (pt.verify_freeze, lambda at: pt.evaluate(at, **MERGED)):
                    with self.assertRaises(SystemExit):
                        call(self.here)
                path.unlink()
                with self.assertRaises((SystemExit, FileNotFoundError)):
                    pt.verify_freeze(self.here)
                path.write_bytes(held)
        self.assertFalse(self.target.exists())
        pt.verify_freeze(self.here)

    def test_a_changed_byte_in_any_pinned_code_file_refuses(self):
        pt.freeze(self.here)
        real, files = pr.sha256, list(pt.code_hashes())
        for changed in files:
            def sha(path):
                return '0' * 64 if str(path).endswith(changed) else real(path)
            with self.subTest(file=changed), patch.object(pr, 'sha256', sha):
                self.refuses('code file', pt.verify_freeze, self.here)

    def test_a_changed_rule_refuses(self):
        pt.freeze(self.here)
        for where, name, value, key in (
                (pt, 'SEED', 1, 'seed'), (pt, 'EPS', 1e-2, 'eps'), (pt, 'DIRECTIONS', 3, 'directions'),
                (pt, 'KEPT', {'D512': 8}, 'kept'), (pt, 'LARGEST_LOSS', 0.05, 'bars'), (pt, 'SAME', 1.0, 'tolerance'),
                (pt, 'TIED', 0.0, 'tied'), (pt, 'CHOICES', {}, 'choices'), (pt, 'RULES', {}, 'rules'),
                (pt, 'ARM_RULES', {}, 'arms'), (pt, 'ENVIRONMENT', {}, 'environment'), (pe, 'DRAWS', 9, 'draws'),
                (pe, 'K', 3, "'k'"), (pe, 'L2', 1.0, 'fit'), (public_roles_fit, 'TOL', 1.0, 'fit'),
                (public_roles_fit, 'MAX_ITER', 1, 'fit'), (pe, 'BARS', {**pe.BARS, 'better': 0.02}, 'bars')):
            with self.subTest(name=name), patch.object(where, name, value):
                self.refuses(key, pt.verify_freeze, self.here)

    def test_the_freeze_stands_once_step_2_began(self):
        pt.freeze(self.here)
        pt.freeze(self.here)
        self.target.write_text('{}')
        self.refuses('step 2', pt.freeze, self.here)
        self.refuses('step 2', pt.verify_freeze, self.here)
        self.assertTrue(pt.verify_freeze(self.here, allow_step2=True)['ok'])
        self.target.unlink()
        (self.here.out / 'stray.txt').write_text('x')
        self.refuses('unknown', pt.verify_freeze, self.here)

    def test_no_freeze_on_an_unfinished_run_of_bm07(self):
        for name in ('results.json', 'encode/done.json'):
            path = self.bm07.out / name
            held = path.read_bytes()
            path.unlink()
            with self.subTest(name=name), self.assertRaises(SystemExit):
                pt.freeze(self.here)
            path.write_bytes(held)
        block = self.bm07.out / 'encode' / 'S-dev-000.npz'
        block.write_bytes(block.read_bytes() + b' ')
        self.refuses('changed since it was encoded', pt.freeze, self.here)
        self.assertFalse(self.here.record.exists())

    def test_step_1_does_no_arithmetic_on_the_vectors(self):
        """D-034: freeze, verify-freeze and count read hashes, shapes and counts."""
        def touched(*args, **kw):
            raise AssertionError('a vector of the dataset was used')
        names = [(pt, 'principal'), (pt, 'matrices'), (pt, 'directions'), (pe, 'unit'), (pr, 'centre'),
                 (np.linalg, 'eigh'), (np.linalg, 'norm'), (public_roles_fit, 'minimise'), (pt, 'bm07_figures')]
        with contextlib.ExitStack() as held:
            for where, name in names:
                held.enter_context(patch.object(where, name, touched))
            pt.count(self.here)
            pt.freeze(self.here)
            pt.verify_freeze(self.here)

    def test_the_files_beside_stay_untouched(self):
        (self.here.data / 'freeze.json').write_text('bm04')

        def others():
            return {str(p): p.read_bytes() for p in self.here.data.rglob('*') if p.is_file() and
                    not p.is_relative_to(self.here.out)}
        before = others()
        self.evaluated()
        self.assertEqual(others(), before)
        self.assertEqual({p.name for p in self.here.out.iterdir()}, {'freeze.json', 'results.json'})


# --- evaluate, against a reference written from the row -----------------------------------------------------------

def reference(rows, one) -> dict:
    """What ``evaluate`` has to give. ``one(arm, text, context)`` is BM-07's encoder; the transforms are those of
    ``experiments/arms/whitening.py`` and a singular value decomposition; no function of the module is used."""
    def items(s):
        return [(t, lab, (s, a), i, len(r['labels'])) for a, r in enumerate(rows[s])
                for i, (t, lab) in enumerate(zip(r['sentences'], r['labels']))]
    train, read = items('train'), items('dev') + items('test')
    groups = [(s, a) for s in ('dev', 'test') for a in range(len(rows[s]))]
    drawn = np.random.default_rng(91000107).integers(0, len(groups), (2000, len(groups)))
    times = np.array([[list(row).count(g) for g in range(len(groups))] for row in drawn])
    weight = times[:, [groups.index(x[2]) for x in read]]
    parts = {'all': np.ones(len(read), bool), **{s: np.array([x[2][0] == s for x in read]) for s in ('dev', 'test')}}
    texts = {x[0] for x in read}
    pool = [i for i, x in enumerate(train) if x[0] not in texts]
    y, where = np.array([x[1] for x in read]), bm07.place_columns(train, read)
    fifth = {id(x): 5 * x[3] // x[4] for x in (*train, *read)}

    def plain(side):
        got, homes = [bm07.length_one(np.float32(one('S', x[0], ''))) for x in side], [x[2] for x in side]
        return np.array([v - np.mean([u for u, h in zip(got, homes) if h == g], axis=0) for v, g in zip(got, homes)])
    T, Z = plain(train), plain(read)
    blank = [[not bm07.length_one(v).any() for v in side] for side in (T, Z)]
    mean, (_, s, V) = T.mean(0), np.linalg.svd(T - T.mean(0), full_matrices=False)
    vectors = {'C': (T, Z)}
    for arm, fitted in (('W', fit_whitening(T, Level.SENTENCE, 1e-6)), ('T', fit_abtt(T, Level.SENTENCE, 2))):
        vectors[arm] = tuple(np.array(list(fitted.apply_batch(side))) for side in (T, Z))
    for arm, k in KEPT.items():
        vectors[arm] = tuple((side - mean) @ V[:k].T for side in (T, Z))
    held = {'T': 2, **KEPT}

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
    for arm, (A, B) in vectors.items():
        roles = predicted(np.hstack([where[0], A]), np.hstack([where[1], B]))
        alone = predicted(A, B)
        P, Q = ([np.zeros(len(v)) if none else bm07.length_one(v) for v, none in zip(side, empty)]
                for side, empty in ((A, blank[0]), (B, blank[1])))
        P, near = np.array([P[i] for i in pool]), []
        for q in Q:
            cosines = [round(float(c), 12) for c in P @ q]
            near.append([pool[j] for j in sorted(range(len(pool)), key=lambda j: (-cosines[j], j))[:5]])
        hit = np.array([sum(train[i][1] == lab for i in row) for row, lab in zip(near, y)])
        fifths = [[fifth[id(train[i])] == fifth[id(x)] for i in row] for row, x in zip(near, read)]
        arms[arm] = {
            'task1': role_figures(roles), 'task2': {'p_at_5': hit.mean() / 5},
            'zero_vectors': {'pool': sum(not p.any() for p in P), 'read': sum(not q.any() for q in Q)},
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

    def minus(a, p, key, figure):
        d = [x - z for x, z in zip(draws[a][p][key], draws['C'][p][key]) if not math.isnan(x - z)]
        return {'difference': figure(arms[a])[key] - figure(arms['C'])[key],
                'interval': list(np.quantile(d, [0.025, 0.975])), 'left_out': 2000 - len(d)}
    readings, smallest = {}, None
    for a in ARMS[1:]:
        got = {'task1': minus(a, 'all', 'macro_f1', lambda arm: arm['task1']),
               'task2': minus(a, 'all', 'p_at_5', lambda arm: arm['task2']),
               'dev_test_apart': {p: {k: minus(a, p, k, lambda arm: arm['beside']['dev_test_apart'][p])
                                      for k in ('macro_f1', 'p_at_5')} for p in ('dev', 'test')}}
        for t in ('task1', 'task2'):
            d, (low, high) = got[t]['difference'], got[t]['interval']
            if a in 'WT':
                got[t]['reading'] = BETTER if d >= 0.03 and low > 0 else NO_BETTER if d < 0.01 else UNDECIDED
            else:
                got[t]['reading'] = KEEPS if low > -0.03 else LOSES if d <= -0.03 and high < 0 else UNDECIDED
        both = {got[t]['reading'] for t in ('task1', 'task2')}
        if a in 'WT':
            got['consequence'] = pt.CONSEQUENCES[0 if both == {BETTER} else 1 if both == {NO_BETTER} else 2]
        elif both == {KEEPS}:
            smallest = a  # the arms come from the largest to the smallest
        readings[f'{a} minus C'] = got
    place = predicted(*where)
    predictions['position_and_length_alone'] = place.tolist()
    return {
        'read_sentences': len(read), 'read_abstracts': len(groups), 'pool': len(pool),
        'left_out_of_the_pool': len(train) - len(pool), 'arms': arms, 'predictions': predictions,
        'position_and_length_alone': role_figures(place), 'readings': readings,
        'smallest_that_keeps_the_role': smallest,
        'share_of_the_variance': {a: float((s[:k] ** 2).sum() / (s ** 2).sum()) for a, k in held.items()}}


class WeakWorld(World):
    """BM-07's weak, unequal vectors, with abstracts repeated in ``train`` and abstracts of one sentence. The sentences
    of one train and one dev abstract differ by next to nothing: zero once centred, and not zero once whitened."""
    name, kind, seed, noise = 'weak', bm07.WeakEncoder, 2, 0
    invent = bm07.ReferenceTests.invent

    def before_bm07(self):
        plain = self.kind.one

        def one(encoder, arm, text, context):
            bare = text.replace('so ', '')
            if not bm07.of_dataset(text):
                return plain(encoder, arm, bare, context)
            for home in (' train 12 ', ' dev 3 '):
                if home in text:
                    v, u = rng(home).normal(size=(2, 12))
                    v, u = v / np.linalg.norm(v), np.linalg.qr(np.stack([v, u]).T)[0][:, 1]
                    return v + u * (7e-6 if int(text.split(' ')[-1]) % 2 else -7e-6)
            # directions of unequal variance, as an encoder has them
            v = plain(encoder, arm, bare, context) + rng(text).normal(size=12) * 0.1
            v = v * np.linspace(1.6, 0.5, 12)
            v[10:] += rng(text, 'noise').normal(size=2) * self.noise
            return v
        p = patch.object(self.kind, 'one', one)
        p.start()
        self.addCleanup(p.stop)


class NoisyWorld(WeakWorld):
    """The same, but the two directions of most variance hold noise alone, so that W and T help."""
    name, seed, noise = 'noisy', 1, 4


class ReferenceTests(WeakWorld):
    read_as = {NO_BETTER, KEEPS, LOSES, UNDECIDED}
    agrees = bm07.ReferenceTests.agrees

    def test_every_figure_interval_and_reading(self):
        fits, real, read = [], public_roles_fit.minimise, []

        def fitted(X, y, classes, l2, max_iter):
            fits.append((X.shape, classes, l2, max_iter))
            return real(X, y, classes, l2, max_iter)

        def spy(name):
            kept = getattr(pt, name)

            def reads(difference, interval, converged=True):
                read.append((difference, interval))
                return kept(difference, interval, converged)
            return patch.object(pt, name, reads)
        with patch.object(public_roles_fit, 'minimise', fitted), spy('reading'), spy('kept_reading'):
            got = self.evaluated()
        stored = json.loads(self.target.read_text())
        want = reference(self.rows, self.encoder.one)
        self.agrees(stored, want)
        self.agrees(got, {k: v for k, v in want.items() if k != 'predictions'})
        self.assertNotIn('predictions', got)
        self.assertEqual(tuple(got['arms']), ARMS)
        # every fit on all of train; task 1 has the 45 columns of position and length in every arm
        n = sum(len(r['labels']) for r in self.rows['train'])
        sizes = [45] + [45 + k for k in (12, 12, 12, 8, 4, 2)] + [12, 12, 12, 8, 4, 2]
        self.assertEqual(sorted(fits), sorted(((n, k), 5, 0.01, 20_000) for k in sizes))
        tasks = [got['readings'][f'{a} minus C'][t] for a in ARMS[1:] for t in ('task1', 'task2')]
        self.assertEqual(read, [(t['difference'], t['interval']) for t in tasks])
        # the example is worth something: the arms differ, the readings too, and the thin abstracts count as zero
        for figure in (lambda a: a['task1']['macro_f1'], lambda a: a['task2']['p_at_5'],
                       lambda a: a['beside']['same_fifth']):
            self.assertGreaterEqual(len({figure(got['arms'][a]) for a in ARMS}), 5)
        self.assertEqual({t['reading'] for t in tasks}, self.read_as)
        for a in ARMS:
            for side, some in (('pool', ('train',)), ('read', ('dev', 'test'))):
                thin = {'pool': 12, 'read': 3}[side]
                self.assertGreater(got['arms'][a]['zero_vectors'][side], len(self.rows[some[0]][thin]['labels']) - 1)

    def test_the_thin_abstracts_would_not_stay_zero_by_themselves(self):
        X = self.plain()
        mean, values, E = pt.principal(X)
        blank = ~pe.unit(X)[0].any(1)
        self.assertGreater(pe.unit((X - mean) @ pt.matrices(values, E)['W'])[0][blank].any(1).sum(), 0)

    def test_readings_at_the_bar_use_unrounded_values(self):
        stored = self.evaluated()['readings']
        for a in ('W', 'T'):
            for task in ('task1', 'task2'):
                d, low = stored[f'{a} minus C'][task]['difference'], stored[f'{a} minus C'][task]['interval'][0]
                for bar, under in ((d, False), (math.nextafter(d, 1), True)):
                    with patch.object(pe, 'BARS', {'better': 9, 'no_better': bar}):
                        want = NO_BETTER if under else UNDECIDED
                        self.assertEqual(self.once_more()['readings'][f'{a} minus C'][task]['reading'], want)
        low = stored['D512 minus C']['task2']['interval'][0]
        for loss, want in ((-low, False), (math.nextafter(-low, 1), True)):
            with patch.object(pt, 'LARGEST_LOSS', loss):
                got = self.once_more()['readings']['D512 minus C']['task2']['reading']
                self.assertEqual(got == KEEPS, want)


class NoisyReferenceTests(ReferenceTests):
    name, seed, noise = NoisyWorld.name, NoisyWorld.seed, NoisyWorld.noise
    read_as = {BETTER, KEEPS, LOSES, UNDECIDED}


class FitTests(WeakWorld):
    def test_every_transform_is_fitted_once_on_the_centred_train_vectors(self):
        pt.freeze(self.here)
        seen, real = [], pt.principal
        with patch.object(pt, 'principal', lambda X: seen.append(X.copy()) or real(X)):
            pt.evaluate(self.here, **MERGED)
        self.assertEqual(len(seen), 1)
        np.testing.assert_allclose(seen[0], self.plain(), rtol=0, atol=1e-12)

    def test_the_read_vectors_change_no_transform(self):
        pt.freeze(self.here)
        real, kept = pc.load_vectors, []

        def other(at, digest, rows):
            V, done = real(at, digest, rows)
            for s in ('dev', 'test'):
                V['S'][s] = V['S'][s][::-1] * 3 + 1
            return V, done
        for load in (real, other):
            with patch.object(pc, 'load_vectors', load), patch.object(pt, 'same_figures', lambda a, b: None), \
                    patch.object(pt, 'matrices', lambda v, E, _r=pt.matrices: kept.append(_r(v, E)) or kept[-1]):
                self.once_more()
        for arm in ARMS[1:]:
            self.assertEqual(kept[0][arm].tolist(), kept[1][arm].tolist())


class FewAbstractsTests(World):
    name = 'few'

    def invent(self):
        return {**super().invent(), 'dev': bm07.abstracts('dev', 3), 'test': bm07.abstracts('test', 2)}

    def test_a_draw_without_a_split_has_no_share_and_is_counted(self):
        got = self.evaluated()
        drawn = np.random.default_rng(91000107).integers(0, 5, (2000, 5))
        for split, n in (('dev', int((drawn >= 3).all(1).sum())), ('test', int((drawn < 3).all(1).sum()))):
            self.assertGreater(n, 0)
            for contrast in got['readings'].values():
                apart = contrast['dev_test_apart'][split]
                self.assertEqual((apart['p_at_5']['left_out'], apart['macro_f1']['left_out']), (n, 0))
                self.assertEqual((contrast['task1']['left_out'], contrast['task2']['left_out']), (0, 0))


class EvaluateTests(World):
    def test_a_full_pass_runs_once_and_shows_no_text(self):
        got = self.evaluated()
        self.assertEqual((got['row'], got['seed'], got['draws']), ('BM-08', 91000107, 2000))
        self.assertEqual(got['freeze_sha256'], pr.sha256(self.here.out / 'freeze.json'))
        self.assertEqual(got['environment'], ENVIRONMENT)
        self.assertEqual(got['same_as_bm07'], {
            'results_sha256': pr.sha256(self.bm07.out / 'results.json'), 'tolerance': 1e-9})
        for a in ARMS:
            self.assertTrue(got['arms'][a]['fit']['converged'])
            self.assertTrue(got['arms'][a]['beside']['vectors_alone']['fit']['converged'])
        text = self.target.read_text()
        for words in bm07.WORDS.values():
            self.assertNotIn(words, text)
        self.assertEqual([p.name for p in self.here.out.iterdir() if p.suffix == '.part'], [])
        self.refuses('already', pt.evaluate, self.here, **MERGED)
        self.assertEqual(self.target.read_text(), text)

    def test_results_are_whole_or_absent(self):
        pt.freeze(self.here)

        def half(path, data):
            path.with_name(path.name + '.part').write_bytes(data[:9])
            raise RuntimeError('power cut')
        with patch.object(pe, '_write_bytes', half), self.assertRaises(RuntimeError):
            pt.evaluate(self.here, **MERGED)
        self.assertFalse(self.target.exists())

    def test_the_same_draws_for_every_arm_and_both_tasks(self):
        calls = []
        with patch.object(pt, 'draw_weights', lambda n, _real=pt.draw_weights: calls.append(n) or _real(n)):
            self.evaluated()
        self.assertEqual(calls, [11])

    def test_a_fit_that_does_not_converge_decides_task_1_only(self):
        real = public_roles_fit.minimise
        order = ['position', *(f'{a}{kind}' for a in ARMS for kind in ('', ' alone'))]
        path = self.bm07.out / 'results.json'
        whole = path.read_bytes()
        for stopped in ('C', 'W', 'T', 'D512', 'D128', 'W alone', 'position'):
            calls = []

            def stops_early(A, y, classes, l2, max_iter):
                calls.append(1)
                hit = order[len(calls) - 1:len(calls)] == [stopped]
                return real(A, y, classes, l2, 1 if hit else max_iter)
            with self.subTest(stopped=stopped), patch.object(public_roles_fit, 'minimise', stops_early):
                path.write_bytes(whole)
                if stopped == 'C':  # then BM-07's fit, the second of its run too, stopped in the same place
                    path.unlink()
                    pc._evaluate(self.bm07, pr.sha256(self.bm07.out / 'freeze.json'), path)
                    self.assertFalse(json.loads(path.read_text())['arms']['S']['fit']['converged'])
                    calls.clear()
                got = self.once_more()
                self.assertEqual({a for a in ARMS if not got['arms'][a]['fit']['converged']}, {stopped} & set(ARMS))
                undecided = set(ARMS[1:]) if stopped == 'C' else {stopped} & set(ARMS)
                for a in ARMS[1:]:
                    one, two = (got['readings'][f'{a} minus C'][t]['reading'] for t in ('task1', 'task2'))
                    self.assertEqual(one == UNCONVERGED, a in undecided)
                    self.assertNotEqual(two, UNCONVERGED)
                    if a in 'WT' and a in undecided:
                        self.assertEqual(got['readings'][f'{a} minus C']['consequence'], pt.CONSEQUENCES[2])
                self.assertNotIn(got['smallest_that_keeps_the_role'], undecided)

    def test_refuses_when_c_is_not_bm07s_s_before_any_transform(self):
        path = self.bm07.out / 'results.json'
        held = json.loads(path.read_text())

        def fitted(X):
            raise AssertionError('a transform was fitted')
        for task, key in (('task1', 'macro_f1'), ('task2', 'p_at_5')):
            theirs = json.loads(json.dumps(held))
            theirs['arms']['S'][task][key] += 1e-6
            path.write_text(json.dumps(theirs))
            pt.freeze(self.here)
            with self.subTest(task=task), patch.object(pt, 'principal', fitted):
                self.refuses('BM-07', pt.evaluate, self.here, **MERGED)
        for change in ({'row': 'BM-06'}, {'freeze_sha256': '0' * 64}):
            path.write_text(json.dumps({**held, **change}))
            pt.freeze(self.here)
            with self.subTest(change=change), patch.object(pt, 'principal', fitted):
                self.refuses('not the result', pt.evaluate, self.here, **MERGED)
        self.assertFalse(self.target.exists())

    def test_refuses_without_the_merged_record_or_the_frozen_environment(self):
        self.refuses('missing', pt.evaluate, self.here, **MERGED)
        pt.freeze(self.here)
        self.refuses('origin/main', pt.evaluate, self.here, merged=lambda record: False)
        asked = []
        with patch.object(pe, 'load_rows', side_effect=RuntimeError('stop')), self.assertRaises(RuntimeError):
            pt.evaluate(self.here, merged=lambda record: asked.append(record) or True)
        for change in ({'numpy': '2.0.0'}, {'threads': ['4', '4', '8']}, {'threads': [None] * 3}):
            with self.subTest(change=change), patch.object(pt, 'environment', lambda: {**ENVIRONMENT, **change}):
                self.refuses('needs', pt.evaluate, self.here, **MERGED)
        with patch.object(pe, '_check_environment', side_effect=SystemExit('refused: needs the card')):
            self.refuses('needs the card', self.once_more)
        self.assertFalse(self.target.exists())

    def test_no_socket_to_another_host(self):
        pt.freeze(self.here)

        def calls(*args, **kw):
            socket.create_connection(('192.0.2.1', 443), timeout=0.01)
        with patch.object(public_roles_fit, 'minimise', calls), self.assertRaises(PermissionError):
            pt.evaluate(self.here, **MERGED)

    def test_every_repository_file_that_runs_is_pinned(self):
        pt.freeze(self.here)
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
            pt.evaluate(self.here, **MERGED)
        finally:
            watch.set_events(tool, 0)
            watch.free_tool_id(tool)
        ran = {f for f in repository_files(used) if not f.startswith('tests/')}
        self.assertLessEqual({'principal', 'matrices', 'minimise', 'arm_a', 'kappa', 'load_vectors'}, functions)
        self.assertEqual(ran - set(pt.code_hashes()), set())
        self.assertLessEqual({'experiments/public_transforms.py', 'experiments/public_context.py',
                              'experiments/arms/whitening.py'}, set(pt.code_hashes()))


class CommandTests(World):
    def test_the_command_line(self):
        where = [x for f in pt.Paths._fields for x in (f'--{f}', str(getattr(self.here, f)))]
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            for cmd in ('count', 'freeze', 'verify-freeze'):
                self.assertEqual(pt.main([cmd, *where]), 0)
        for words in bm07.WORDS.values():
            self.assertNotIn(words, shown.getvalue())
        self.refuses('origin/main', pt.main, ['evaluate', *where])
        self.target.write_text('{}')
        self.refuses('step 2', pt.main, ['verify-freeze', *where])
        with contextlib.redirect_stdout(shown):
            self.assertEqual(pt.main(['verify-freeze', '--allow-step2-outputs', *where]), 0)

    def test_the_defaults_are_the_production_paths(self):
        root = Path('/work/embed-write/output/public/csabstruct')
        self.assertEqual(pt.PRODUCTION[:3], (pr.OUT, pr.OUT / 'bm08', pr.OUT / 'bm07'))
        self.assertEqual(pr.OUT.parts[-3:], root.parts[-3:])
        self.assertEqual(pt.PRODUCTION.record, pt.REPO / 'experiments/preregistration/public_transforms.json')

    def test_importing_loads_no_model_library(self):
        code = "import sys, experiments.public_transforms; print('torch' in sys.modules, 'onnxruntime' in sys.modules)"
        got = subprocess.run([sys.executable, '-c', code], cwd=pt.REPO, capture_output=True, text=True, check=True,
                             env={**os.environ, 'PYTHONPATH': str(pt.REPO), 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(got.stdout.split(), ['False', 'False'])


if __name__ == '__main__':
    unittest.main()
