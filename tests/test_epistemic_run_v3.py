"""EP-30: the frozen dimension run on frame version 3 (LLM-built); offline.

Synthetic texts and stub embedders, except ``PrivateOldFreezeTests``, which reads the private output and is skipped without it."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_distinct as distinct
from experiments import epistemic_run_v3 as rv
from experiments import epistemic_stats as es
from tests.test_epistemic_dims import synthetic_freeze
from tests.test_epistemic_frame_v3_freeze import v3_stats

ROOT = Path(os.environ.get('EMBED_WRITE_OUTPUT', '/work/embed-write/output'))
MODEL = Path(os.environ.get('EMBED_WRITE_MODEL', '/home/dev/.cache/embed-write/models/bge-m3'))


def windows_of(n):
    return np.array([[i, i + 1] for i in range(n - 1)])


class WindowFigureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.n = 400
        self.sentence = rng.normal(size=self.n)
        self.members = windows_of(self.n)
        self.mean = self.sentence[self.members].mean(axis=1)
        m = rng.integers(-1, 2, size=len(self.members)).astype(float)
        self.axis = {'m': m, 'high': m > 0, 'low': m < 0, 'free': m == 0, 'marked': m != 0}
        self.mask = np.ones(len(self.members), bool)
        self.doc = np.repeat(np.arange(4), len(self.members) // 4 + 1)[:len(self.members)]
        self.draws = es.document_draws(4, 20, 1)

    def rows(self, windows):
        return rv.window_rows(windows, self.sentence, self.members, self.mask, self.axis, self.doc, self.draws, 'window2')

    def test_window_figure_and_its_member_mean_are_both_reported(self):
        got = self.rows(self.mean + 0.001)
        self.assertEqual(set(got), {'pole_auc', 'agreement', 'marked_agreement'})
        for name, row in got.items():
            with self.subTest(name):
                self.assertIn('window_figure', row)
                self.assertIn('member_mean_figure', row)
                self.assertAlmostEqual(row['window_figure'], row['member_mean_figure'], places=6)
                self.assertFalse(row['material'])
                self.assertEqual(row['bound'], rv.BOUND)

    def test_a_planted_difference_is_material_for_every_figure(self):
        windows = self.mean + 5 * self.axis['m']  # the window follows the markers, its members do not
        for name, row in self.rows(windows).items():
            with self.subTest(name):
                self.assertTrue(row['material'])
                self.assertGreater(row['window_figure'], row['member_mean_figure'])

    def test_member_mean_uses_the_member_sentences_not_the_window(self):
        row = self.rows(np.zeros(len(self.members)) + np.arange(len(self.members)) * 1e-9)['agreement']
        self.assertAlmostEqual(row['member_mean_figure'], es.spearman(self.axis['m'], self.mean))

    def test_an_undefined_figure_is_reported_not_dropped(self):
        self.axis['marked'][:] = False
        got = self.rows(self.mean)
        self.assertIn('undefined', got['marked_agreement'])
        self.assertIn('member_mean_figure', got['agreement'])


class SplitCheckTests(unittest.TestCase):
    def test_data_and_code_are_reported_apart(self):
        record = {'files': {'a.py': '1', 'b.py': '2'}, 'vectors': {'sentence': 'x'}, 'frozen_at': 't'}
        state = {'files': {'a.py': '1', 'b.py': '3'}, 'vectors': {'sentence': 'y'}}
        got = rv.split_check(record, state, ('files',), ['headline fault', 'a data fault'], ('headline fault',))
        self.assertEqual(got['data'], ['vectors: sentence', 'a data fault'])
        self.assertEqual(got['code'], ['files: b.py', 'headline fault'])

    def test_matching_freeze_has_neither_part(self):
        record = {'files': {'a.py': '1'}, 'vectors': {'sentence': 'x'}, 'frozen_at': 't'}
        self.assertEqual(rv.split_check(record, copy.deepcopy(record) | {'frozen_at': 'u'}, ('files',)), {'data': [], 'code': []})

    def test_a_field_only_one_side_has_counts(self):
        self.assertEqual(rv.split_check({'definitions': 'a'}, {}, ('definitions',))['code'], ['definitions'])
        self.assertEqual(rv.split_check({}, {'units': {'n': 1}}, ())['data'], ['units: n'])

    def test_file_drift_is_undisclosed_unless_already_there_at_a_base(self):
        name = 'experiments/epistemic_dims.py'
        at_head = ec.sha256(Path(rv.HERE.parent / name))
        self.assertEqual(rv.drifted_at(name, '0' * 64), list(rv.BASES))
        with mock.patch.object(rv.subprocess, 'run') as git:
            git.return_value = mock.Mock(returncode=0, stdout=(rv.HERE.parent / name).read_bytes())
            self.assertEqual(rv.drifted_at(name, at_head), [])

    def test_drift_not_there_at_a_base_is_undisclosed(self):
        name = 'experiments/epistemic_dims.py'
        at_head = ec.sha256(rv.HERE.parent / name)
        known = sorted(rv.KNOWN_DRIFT['ep17'])[0]
        with mock.patch.object(rv, 'drifted_at', side_effect=lambda p, r: [] if r == at_head else list(rv.BASES)):
            got = rv.undisclosed('ep17', [f'files: {name}', known, 'definitions: new_field'], 'files', {name: at_head})
            self.assertEqual(got, [f'files: {name}', 'definitions: new_field'])
            self.assertEqual(rv.undisclosed('ep17', [f'files: {name}', known], 'files', {name: '0' * 64}), [])
            self.assertEqual(rv.undisclosed('ep21', [known], 'files', {}), [known])

    def test_old_freezes_check_needs_both_parts_clean(self):
        ok = {'data': [], 'code': ['files: x'], 'undisclosed': []}
        self.assertTrue(rv.old_freezes_check({'ep17': ok}))
        self.assertFalse(rv.old_freezes_check({'ep17': ok | {'data': ['vectors: sentence']}}))
        self.assertFalse(rv.old_freezes_check({'ep17': ok | {'undisclosed': ['files: x']}}))


class FreezeAndRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls._tmp.name)
        (root / 'v3').mkdir()
        (root / 'v2').mkdir()
        base, _, _ = synthetic_freeze(root / 'v3', v3_stats)
        cls.v2, _, _ = synthetic_freeze(root / 'v2')
        for k, f in (('ep21', 'metrics.json'), ('ep27', 'run.json')):
            (root / k).mkdir()
            (root / k / f).write_text('{}')
        (root / 'ep27' / 'freeze.json').write_text(json.dumps({'rule': distinct.RULE}))
        for paths in (base, cls.v2):
            (Path(paths['vectors']) / 'check.txt').write_text(json.dumps({k: {'passed': True} for k in rv.dims.KINDS}))
        cls.paths = {'out': root / 'ep30', 'units': base['units'], 'vectors': base['vectors'], 'frame': base['frame'],
                     'ep17': base['out'], 'ep21': root / 'ep21', 'ep27': root / 'ep27', 'model_dir': base['model_dir']}
        cls.pin = ec.sha256(base['frame'])
        with contextlib.redirect_stdout(io.StringIO()):
            cls.record = rv.freeze(cls.paths, cls.pin)
            cls.out = rv.run(cls.paths, cls.pin)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_freeze_holds_rule_expectations_seeds_and_frame(self):
        self.assertEqual(self.record['rule'], distinct.RULE)
        self.assertEqual(self.record['expected'], rv.EXPECTED)
        self.assertEqual(self.record['seeds'], {'draws': 1000, 'seed': 313})
        self.assertEqual(self.record['frame_version'], 3)
        self.assertTrue(self.record['units_definition'].startswith('Version-3 sentences'))
        self.assertIn('experiments/epistemic_run_v3.py', self.record['code'])

    def test_every_window_figure_has_its_member_mean_beside_it(self):
        for kind in ('window2', 'window3'):
            for d in rv.JUDGED:
                for name in rv.WINDOW_FIGURES:
                    row = self.out['windows'][kind][d][name]
                    with self.subTest(kind=kind, d=d, name=name):
                        if 'undefined' not in row:
                            self.assertEqual({'window_figure', 'member_mean_figure', 'difference', 'material'} - set(row), set())
        defined = [r for k in ('window2', 'window3') for d in rv.JUDGED for r in self.out['windows'][k][d].values()
                   if 'undefined' not in r]
        self.assertTrue(defined)

    def test_run_reports_poles_rule_variants_change_and_expectation(self):
        self.assertEqual(set(self.out['poles']), {*rv.JUDGED, *rv.REPORTED})
        self.assertEqual(set(self.out['rule']['variants']), set(distinct.RULE['variants']))
        self.assertEqual(set(self.out['as_expected']), set(rv.JUDGED))
        self.assertEqual(set(self.out['against']), {'poles', 'rule', 'windows'})
        self.assertTrue((self.paths['out'] / 'run.json').exists())

    def test_a_second_freeze_or_run_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'one freeze per run'):
            rv.freeze(self.paths, self.pin)
        with self.assertRaisesRegex(SystemExit, 'one run per freeze'):
            rv.run(self.paths, self.pin)

    def test_another_frame_hash_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'not the frame of version 3'):
            rv.freeze(self.paths | {'out': self.root / 'other'}, '0' * 64)
        with self.assertRaisesRegex(SystemExit, 'not the frame of version 3'):
            rv.check_freeze(self.paths, '0' * 64)

    def test_version_2_frame_units_or_vectors_are_refused(self):
        frame_v2 = self.paths | {k: self.v2[k] for k in ('frame', 'units', 'vectors')} | {'out': self.root / 'v2run'}
        with self.assertRaisesRegex(SystemExit, 'frame version 2; ep30 runs on frame version 3 only'):
            rv.freeze(frame_v2, self.pin)
        s = rv.state(self.paths)
        for kind in rv.dims.KINDS:
            other = copy.deepcopy(s)
            other['vector_marks'][kind]['units_sha256'] = '1' * 64
            with self.subTest(kind):
                self.assertIn(f'{kind} vectors belong to other units', rv.faults(other, self.pin))

    def test_a_rule_other_than_ep27s_is_refused(self):
        with mock.patch.dict(distinct.RULE, {'least': 299}):
            with self.assertRaisesRegex(SystemExit, 'the rule differs from the rule of the ep27 freeze'):
                rv.freeze(self.paths | {'out': self.root / 'other'}, self.pin)

    def test_a_failed_or_missing_vector_check_is_refused(self):
        s = rv.state(self.paths)
        self.assertEqual(rv.faults(s, self.pin), [])
        for check in (None, {k: {'passed': k != 'window3'} for k in rv.dims.KINDS}):
            with self.subTest(check=check):
                self.assertIn('the vector check (check.txt of epistemic_vectors_v3) is missing or did not pass',
                              rv.faults(s | {'vector_check': check}, self.pin))

    def test_changed_code_after_the_freeze_is_refused(self):
        with mock.patch.object(rv, 'code_files', return_value={'experiments/epistemic_run_v3.py': '0' * 64}):
            with self.assertRaisesRegex(SystemExit, 'code differs from freeze.json'):
                rv.check_freeze(self.paths, self.pin)

    def test_scores_refuse_directions_of_another_encoding(self):
        dirs = {'x': np.ones(np.load(Path(self.paths['vectors']) / 'vectors-sentence.npy', mmap_mode='r').shape[1])}
        with self.assertRaisesRegex(ValueError, 'different encoding identities'):
            rv.scores(self.paths['vectors'], 'sentence', dirs, {'a': '0' * 64}, {'b': '0' * 64})


@unittest.skipUnless((ROOT / 'epistemic-dims' / 'ep27' / 'freeze.json').exists() and MODEL.exists(),
                     'private output or model absent')
class PrivateOldFreezeTests(unittest.TestCase):
    def test_old_freezes_data_still_match_and_code_drift_is_listed(self):
        got = rv.old_freezes(ROOT, MODEL)
        for name in rv.OLD:
            with self.subTest(name):
                self.assertEqual(got[name]['data'], [])
                self.assertEqual(got[name]['undisclosed'], [])
                self.assertIn(f'{"code" if name == "ep27" else "files"}: experiments/epistemic_dims.py', got[name]['code'])
        self.assertTrue(rv.old_freezes_check(got))


if __name__ == '__main__':
    unittest.main()
