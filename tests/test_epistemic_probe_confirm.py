"""EP-48 one-shot script: the draw, the hold-out and the three-way rule (synthetic data only)."""
import unittest

import numpy as np

from experiments import epistemic_probe_confirm as pc

RIV = {k: 0.9 for k in pc.RIVALS}


class Draw(unittest.TestCase):
    def test_exclusions_and_cap(self):
        n = 4000
        rng = np.random.default_rng(0)
        doc = rng.integers(0, 40, n)
        hit = rng.random(n) < 0.2
        pair = np.zeros(n, bool)
        pair[::97] = True
        old = set(range(0, n, 13))
        pool = pc.pool_of(hit, old, pair)
        self.assertFalse(hit[pool].any())
        self.assertFalse(pair[pool].any())
        self.assertFalse(set(pool.tolist()) & old)
        got = pc.draw(pool, doc, 600)
        self.assertEqual(len(got), 600)
        self.assertTrue(set(got.tolist()) <= set(pool.tolist()))
        self.assertLessEqual(np.bincount(doc[got]).max(), 30)
        self.assertTrue(np.array_equal(got, pc.draw(pool, doc, 600)))

    def test_cap_refuses_when_too_few_documents(self):
        doc = np.repeat(np.arange(5), 100)
        with self.assertRaises(SystemExit):
            pc.draw(np.arange(500), doc, 200)


class HoldOut(unittest.TestCase):
    def test_no_test_document_in_training(self):
        rng = np.random.default_rng(1)
        doc_tr = rng.integers(0, 30, 300)
        doc_te = rng.integers(0, 40, 200)  # docs 30..39 unseen in training
        folds, which = pc.holdout_plan(doc_tr, doc_te)
        for i, f in enumerate(which):
            train = np.ones(len(doc_tr), bool) if f == -1 else folds[f]
            self.assertNotIn(doc_te[i], set(doc_tr[train].tolist()))
        self.assertTrue((which[doc_te >= 30] == -1).all())
        self.assertTrue((which[doc_te < 30] >= 0).all())

    def test_probe_scores_run(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(300, 8))
        y = X[:, 0] > 0
        doc = rng.integers(0, 30, 300)
        Xt = rng.normal(size=(100, 8))
        s, _ = pc.probe_scores(X, y, doc, Xt, rng.integers(0, 35, 100))
        self.assertFalse(np.isnan(s).any())
        self.assertGreater(np.corrcoef(s, Xt[:, 0])[0, 1], 0.8)


class Rule(unittest.TestCase):
    def test_confirmed(self):
        self.assertEqual(pc.reading(60, .85, (.75, .9), .06, (.01, .1), RIV)[0], 'CONFIRMED')

    def test_not_confirmed(self):
        self.assertEqual(pc.reading(100, .69, (.6, .8), .1, (.05, .2), RIV)[0], 'NOT CONFIRMED')
        self.assertEqual(pc.reading(100, .9, (.8, .95), 0.0, (-.1, .1), RIV)[0], 'NOT CONFIRMED')

    def test_not_decided_reasons(self):
        cases = [(59, .85, (.75, .9), .06, (.01, .1), RIV),
                 (60, .79, (.75, .9), .06, (.01, .1), RIV),
                 (60, .85, (.69, .9), .06, (.01, .1), RIV),
                 (60, .85, (.75, .9), .04, (.01, .1), RIV),
                 (60, .85, (.75, .9), .06, (0.0, .1), RIV),
                 (60, .85, (.75, .9), .06, (.01, .1), RIV | {'negation': .64}),
                 (60, .85, (.75, .9), .06, (.01, .1), RIV | {'document': None})]
        for c in cases:
            self.assertEqual(pc.reading(*c)[0], 'NOT DECIDED', c)

    def test_removed_document_centres(self):
        doc = np.array([0, 0, 1, 1])
        r = pc.removed(np.array([1., 3., 10., 12.]), {k: np.arange(4.) for k in pc.RIVALS[1:]}, doc)
        self.assertTrue(np.allclose(r['document'], [-1, 1, -1, 1]))
        self.assertTrue(np.allclose(r['length'], 0, atol=1e-9) is False)


if __name__ == '__main__':
    unittest.main()
