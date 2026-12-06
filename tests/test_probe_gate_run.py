"""EP-52 one-shot script: the draw, the hold-out, the reading and the grid in force (synthetic data only)."""
import unittest

import numpy as np

from experiments import epistemic_support as su
from experiments import probe_gate_run as gr


def good():
    """Figures that pass every line of the record."""
    alone = {m: {'positives': 100, 'auc': 0.85, 'ci_auc': [0.80, 0.90], 'gain': 0.1, 'ci_gain': [0.02, 0.2]}
             for m in gr.MODELS}
    return {'positives': 100, 'auc': 0.9, 'ci_auc': [0.85, 0.95], 'gain': 0.1, 'ci_gain': [0.05, 0.15],
            'rivals': {k: 0.85 for k in gr.RIVALS}, 't2': {'x': 0.8, 'y': 0.8, 'z': 0.8}, 'alone': alone,
            'cross': {'a_to_b': 0.8, 'b_to_a': 0.8}}


class Draw(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = 6000
        self.doc = rng.integers(0, 40, self.n)
        self.hit = rng.random(self.n) < 0.2
        self.pair = np.zeros(self.n, bool)
        self.pair[::97] = True
        self.old = set(range(0, self.n, 13))

    def test_no_hit_exclusions_cap_and_seed(self):
        pool, got = gr.draw_stratum(self.hit, self.old, self.pair, self.doc, 600, seed=5021, hit=False)
        self.assertFalse(self.hit[got].any())
        self.assertFalse(self.pair[got].any())
        self.assertFalse(set(got.tolist()) & self.old)
        self.assertEqual(len(got), 600)
        self.assertLessEqual(np.bincount(self.doc[got]).max(), int(0.05 * 600))
        again = gr.draw_stratum(self.hit, self.old, self.pair, self.doc, 600, seed=5021, hit=False)[1]
        self.assertTrue(np.array_equal(got, again))
        other = gr.draw_stratum(self.hit, self.old, self.pair, self.doc, 600, seed=5031, hit=False)[1]
        self.assertFalse(np.array_equal(got, other))

    def test_hit_stratum_same_exclusions(self):
        _, got = gr.draw_stratum(self.hit, self.old, self.pair, self.doc, 300, seed=5026, hit=True)
        self.assertTrue(self.hit[got].all())
        self.assertFalse(self.pair[got].any() or set(got.tolist()) & self.old)

    def test_cap_refuses_rather_than_draws_fewer(self):
        doc = np.zeros(self.n, int)
        with self.assertRaises(SystemExit):
            gr.draw_stratum(self.hit, self.old, self.pair, doc, 600, seed=5021, hit=False)

    def test_seeds_follow_the_record(self):
        self.assertEqual([gr.seed_of(k) for k in range(4)], [5021, 5031, 5041, 5051])
        self.assertEqual(gr.seed_of(1, hit=True), 5036)
        self.assertEqual(gr.SIZE, {gr.DIMENSIONS[0]: 600, gr.DIMENSIONS[1]: 1500, gr.DIMENSIONS[2]: 1500,
                                   gr.DIMENSIONS[3]: 1500})
        self.assertEqual(set(gr.HIT_SIZE), set(gr.DIMENSIONS[:2]))


class Holdout(unittest.TestCase):
    def test_no_test_document_in_training_for_every_probe(self):
        rng = np.random.default_rng(1)
        all_docs = np.arange(65)
        fold = gr.fold_of(all_docs)
        self.assertEqual(sorted(set(fold.values())), list(range(10)))
        X_tr, X_te = rng.normal(size=(400, 6)), rng.normal(size=(150, 6))
        doc_tr, doc_te = rng.integers(0, 65, 400), rng.integers(0, 65, 150)
        # one probe per training set, as for the four dimensions' agreed probes used in T2
        for k in range(4):
            y = X_tr[:, k] + rng.normal(size=400) > 0
            scores, pens, used = gr.heldout_scores(X_tr, y, doc_tr, X_te, doc_te, fold)
            self.assertFalse(np.isnan(scores).any())
            for f, train_docs in used.items():
                test_docs = set(doc_te[np.array([fold[int(d)] == f for d in doc_te])].tolist())
                self.assertFalse(test_docs & train_docs)


class Reading(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(gr.reading(good())[0], 'PASS')

    def test_fail_before_positives_floor(self):
        g = good()
        g['positives'], g['auc'] = 10, 0.6
        self.assertEqual(gr.reading(g)[0], 'FAIL')
        g = good()
        g['positives'], g['gain'] = 10, 0.0
        self.assertEqual(gr.reading(g)[0], 'FAIL')

    def test_few_positives_not_decided(self):
        g = good()
        g['alone'][gr.MODELS[1]]['positives'] = 59
        self.assertEqual(gr.reading(g)[0], 'NOT DECIDED')

    def test_rival_t2_cross_miss_not_decided(self):
        for part, key in (('rivals', 'document'), ('t2', 'x'), ('cross', 'a_to_b')):
            g = good()
            g[part][key] = 0.5
            verdict, reason = gr.reading(g)
            self.assertEqual(verdict, 'NOT DECIDED', part)
            self.assertIn(key, reason)

    def test_model_alone_point_fails_low_end_not_decided(self):
        g = good()
        g['alone'][gr.MODELS[0]]['auc'] = 0.64
        self.assertEqual(gr.reading(g)[0], 'FAIL')
        g = good()
        g['alone'][gr.MODELS[0]]['ci_auc'] = [0.64, 0.9]
        self.assertEqual(gr.reading(g)[0], 'NOT DECIDED')

    def test_headline_thresholds(self):
        for change in ({'auc': 0.79}, {'ci_auc': [0.69, 0.9]}, {'gain': 0.04}, {'ci_gain': [0.0, 0.1]}):
            g = good()
            g.update(change)
            self.assertEqual(gr.reading(g)[0], 'NOT DECIDED', change)


class Grid(unittest.TestCase):
    def test_grid_in_force_is_the_record_grid(self):
        before = su.PENALTIES
        try:
            gr.use_grid()
            self.assertEqual(su.PENALTIES, (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0))
            self.assertEqual(su.PENALTIES, gr.record_grid(gr.load_record()))
        finally:
            su.PENALTIES = before


if __name__ == '__main__':
    unittest.main()
