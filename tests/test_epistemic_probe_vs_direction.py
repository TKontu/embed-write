"""EP-45: the split, the sampling rule and the AUC / gain arithmetic of the one-shot probe-vs-direction script."""
import unittest

import numpy as np

from experiments import epistemic_probe_vs_direction as pv


def brute_auc(s, y, w):
    num = den = 0.0
    for i in np.flatnonzero(y):
        for j in np.flatnonzero(~y):
            num += w[i] * w[j] * (1.0 if s[i] > s[j] else 0.5 if s[i] == s[j] else 0.0)
            den += w[i] * w[j]
    return num / den


class Auc(unittest.TestCase):
    def test_weighted_auc_matches_pairs_with_ties(self):
        rng = np.random.default_rng(1)
        s = rng.integers(0, 5, 40).astype(float)  # many ties
        y = rng.random(40) < 0.4
        w = rng.choice([1.0, 3.0], 40)
        self.assertAlmostEqual(pv.auc(s, y, w), brute_auc(s, y, w), places=12)
        self.assertAlmostEqual(pv.auc(s, y), brute_auc(s, y, np.ones(40)), places=12)

    def test_perfect_and_reversed(self):
        y = np.array([0, 0, 1, 1], bool)
        self.assertEqual(pv.auc(np.array([1., 2, 3, 4]), y), 1.0)
        self.assertEqual(pv.auc(np.array([4., 3, 2, 1]), y), 0.0)

    def test_gains_and_document_bootstrap(self):
        rng = np.random.default_rng(2)
        doc = np.repeat(np.arange(20), 10)
        y = rng.random(200) < 0.5
        a = rng.random(200)
        b = a + y * 0.5
        got = pv.gains({'word_list': a, 'direction': b, 'probe': a}, y, np.ones(200), doc, draws=200, seed=3)
        self.assertAlmostEqual(got['direction']['gain'], pv.auc(b, y) - pv.auc(a, y))
        self.assertEqual(got['probe']['gain'], 0.0)
        lo, hi = got['direction']['ci']
        self.assertLessEqual(lo, got['direction']['gain'])
        self.assertGreaterEqual(hi, got['direction']['gain'])
        self.assertEqual(got['probe']['ci'], [0.0, 0.0])

    def test_reading_rule(self):
        self.assertEqual(pv.reading(0.04, [0.01, 0.07], 100, 100), 'stop direction work')
        self.assertEqual(pv.reading(0.09, [0.05, 0.12], 100, 100), 'keep')
        self.assertEqual(pv.reading(0.07, [0.02, 0.12], 100, 100), 'under 0.05 not excluded (point above 0.05)')
        self.assertEqual(pv.reading(0.20, [0.10, 0.30], 59, 100), 'not decided')


class Split(unittest.TestCase):
    def test_folds_hold_whole_documents_out(self):
        doc = np.repeat(np.arange(23), 7)
        seen = np.zeros(len(doc), int)
        for train, test in pv.document_folds(doc):
            self.assertFalse(set(doc[train]) & set(doc[test]))
            seen += test
        self.assertTrue((seen == 1).all())


class Sample(unittest.TestCase):
    def test_strata_cap_and_weights(self):
        rng = np.random.default_rng(4)
        n = 5000
        doc = rng.integers(0, 60, n)
        hit = rng.random(n) < 0.2
        rows, stratum, weight, how = pv.draw(doc, hit, per_stratum=100, share=0.05, seed=9)
        self.assertEqual(len(rows), 200)
        self.assertEqual(int(stratum.sum()), 100)
        self.assertTrue((hit[rows] == stratum).all())
        for s in (True, False):
            self.assertLessEqual(np.bincount(doc[rows[stratum == s]]).max(), 5)
            self.assertAlmostEqual(weight[stratum == s][0], (hit == s).sum() / 100)
        again = pv.draw(doc, hit, per_stratum=100, share=0.05, seed=9)
        self.assertTrue((again[0] == rows).all())
        self.assertEqual(how, {'hit': 'capped', 'no hit': 'capped'})


class Parse(unittest.TestCase):
    def test_batch_reply(self):
        self.assertEqual(pv.parse_batch('1: yes\n2. No\n3) unsure\nnoise', 4), ['yes', 'no', 'unsure', None])
        self.assertEqual(pv.parse_batch('1: yes\n1: no', 1), [None])


if __name__ == '__main__':
    unittest.main()
