"""ZP-16: the fit check of ZP-01's probe reading. Synthetic data only, fixed seeds; no corpus, no provider call."""
import copy
import math
import unittest

import numpy as np

from experiments import moves_zones as mz
from experiments import zone_probe as zp
from tests.test_zone_probe import ZONES, _items


def _collinear(seed=5, n_docs=30, per_doc=30, copies=300):
    """Planted items whose embedding arms repeat one weak signal in ``copies`` near-identical columns: after
    standardisation the step 0.5 overshoots, so 400 steps of the unchanged fit do not settle."""
    items, arms = _items('noise', n_docs=n_docs, per_doc=per_doc, seed=seed)
    rng = np.random.default_rng(seed)
    z = np.array([ZONES.index(it['label']) for it in items])
    base = np.eye(7)[z] * 0.8 + rng.normal(size=(len(items), 7))
    wide = np.repeat(base, copies // 7, axis=1) + 0.05 * rng.normal(size=(len(items), 7 * (copies // 7)))
    arms = {'B': wide, 'C': arms['C'], 'D': np.hstack([wide, arms['E'][:, :4]]), 'E': arms['E']}
    return items, arms


class ArmFitsTest(unittest.TestCase):
    def test_unchanged_fit_matches_fit_predict(self):
        items, arms = _items('vectors', n_docs=12, per_doc=20)
        stored = mz.strip(zp.probe_reading(items, arms, ZONES, draws=20))
        got = zp.arm_fits(items, arms, ZONES, 0)
        for a, r in got.items():
            self.assertEqual(round(r['kappa'], 9), round(stored['directions'][0]['arms'][a]['kappa'], 9))
            self.assertTrue(math.isfinite(r['train_ce']))

    def test_unconverged_fit_differs_and_reads_unstable(self):
        items, arms = _collinear()
        old = zp.arm_fits(items, arms, ZONES, 0)
        new = zp.arm_fits(items, arms, ZONES, 0, **zp.FIT_REFIT)
        self.assertGreater(old['B']['train_ce'], new['B']['train_ce'])
        self.assertGreater(abs(old['B']['kappa'] - new['B']['kappa']), zp.FIT_TOL)
        stored = mz.strip(zp.probe_reading(items, arms, ZONES, draws=20))
        fc = zp.fit_check(items, arms, ZONES, stored, draws=20)
        self.assertTrue(fc['reproduced'])
        self.assertEqual(fc['reading'], "ZP-01's reading rests on an unstable fit")
        self.assertAlmostEqual(fc['ln_k'], math.log(7))
        h = fc['halves'][0]
        self.assertEqual(set(h['arms']), {'A', 'B', 'C', 'D', 'E'})
        self.assertIn('best_minus_A', h)

    def test_settled_fit_reads_stable(self):
        items, arms = _items('vectors', n_docs=12, per_doc=20)
        stored = mz.strip(zp.probe_reading(items, arms, ZONES, draws=20))
        fc = zp.fit_check(items, arms, ZONES, stored, draws=20)
        self.assertTrue(fc['reproduced'])
        self.assertEqual(fc['reading'], "ZP-01's fit is stable at 0.03")
        self.assertLessEqual(fc['max_change'], zp.FIT_TOL)

    def test_cannot_reproduce_stops_and_reports_nothing_else(self):
        items, arms = _items('vectors', n_docs=12, per_doc=20)
        stored = mz.strip(zp.probe_reading(items, arms, ZONES, draws=20))
        bad = copy.deepcopy(stored)
        bad['directions'][1]['arms']['C']['kappa'] += 2e-9
        fc = zp.fit_check(items, arms, ZONES, bad, draws=20)
        self.assertEqual(fc['reading'], 'cannot reproduce')
        self.assertFalse(fc['reproduced'])
        self.assertEqual(set(fc), {'reading', 'reproduced', 'mismatches'})
        self.assertTrue(any('C' in m['path'] for m in fc['mismatches']))


if __name__ == '__main__':
    unittest.main()
