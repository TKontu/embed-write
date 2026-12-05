"""Stability on sentence list version 3 (experiments.epistemic_stability_v3). LLM-built synthetic data only; no corpus."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import epistemic_dims as dims
from experiments import epistemic_stability_v3 as sv


def rows_and_diffs(rng, n=40, dim=8):
    rows = [{'writer': 'w1' if i < n // 2 else 'w2', 'seed': i % 2} for i in range(n)]
    base = rng.normal(size=dim)
    return rows, base + 0.3 * rng.normal(size=(n, dim))


class StabilityTests(unittest.TestCase):
    def test_sets_and_detectors_are_fixed(self):
        self.assertEqual(sv.DETECTORS, ('general_particular', 'attribution_frame'))
        self.assertEqual(sv.SETS, {'ep21': {'length': True}, 'ep21_all_writers': {'length': True, 'writers': 'all'}})

    def test_stability_uses_kept_sentences_and_the_dims_report(self):
        rng = np.random.default_rng(5)
        rows, diffs = rows_and_diffs(rng)
        table = dims.direction_table(diffs, rows)
        vectors = rng.normal(size=(300, 8))
        keep = rng.random(300) < 0.7

        def score_of(t):
            return {k: vectors @ v for k, v in t.items()}

        got = sv.stability({'general_particular': table}, score_of, keep)['general_particular']
        want = dims.stability_report({k: (vectors @ v)[keep] for k, v in table.items()})
        self.assertEqual(got, want)
        self.assertEqual(set(sv.KINDS), set(got))
        self.assertGreater(got['between_writers']['min'], 0.5)  # one shared direction: the writers agree

    def test_old_figures_and_beside(self):
        metrics = {'sets': {s: {'dimensions': {d: {'stability': {k: {'min': 0.5, 'median': 0.6, 'x~y': 0.5}
                                                                    for k in sv.KINDS}} for d in sv.DETECTORS}}
                            for s in sv.SETS}}
        old = sv.old_figures(metrics)
        self.assertEqual(old['ep21']['general_particular']['between_writers'], {'min': 0.5, 'median': 0.6})
        new = {s: {d: {k: {'min': 0.7, 'median': 0.8} for k in sv.KINDS} for d in sv.DETECTORS} for s in sv.SETS}
        b = sv.beside(new, old)
        self.assertEqual(b['ep21_all_writers']['attribution_frame']['single_generations'],
                         {'version_2': 0.5, 'version_3': 0.7, 'change': 0.2})


class FreezeTests(unittest.TestCase):
    def test_one_freeze_and_run_needs_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {'out': Path(tmp)}
            with mock.patch.object(sv, '_state', return_value={'a': 1}), mock.patch.object(sv.rv, 'faults', return_value=[]):
                with self.assertRaises(SystemExit):
                    sv.check_freeze(paths)
                sv.freeze(paths)
                with self.assertRaises(SystemExit):
                    sv.freeze(paths)
                self.assertEqual(sv.check_freeze(paths)['a'], 1)
            with mock.patch.object(sv, '_state', return_value={'a': 2}), mock.patch.object(sv.rv, 'faults', return_value=[]):
                with self.assertRaises(SystemExit):
                    sv.check_freeze(paths)

    def test_faults_refuse_the_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {'out': Path(tmp)}
            with mock.patch.object(sv, '_state', return_value={'a': 1}), \
                    mock.patch.object(sv.rv, 'faults', return_value=['bad vectors']):
                with self.assertRaises(SystemExit):
                    sv.freeze(paths)
            self.assertFalse((Path(tmp) / 'freeze.json').exists())


if __name__ == '__main__':
    unittest.main()
