"""PL-02: synthetic checks of the planted-misplacement detector (fixed seeds; no corpus, no provider)."""
import unittest

import numpy as np

from experiments import planted_misplacement as pm


def _doc(rng, n_par, size, topics, dim=32, noise=0.3):
    """Paragraphs of ``size`` vectors; paragraph j draws around topic ``topics[j]``."""
    return [topics[j][None, :] + noise * rng.standard_normal((size, dim)) for j in range(n_par)]


def _score_docs(docs, seed=pm.SEED):
    hosts = [pm.hosts(len(d)) for d in docs]
    sizes = [[len(d[h]) for h in hs] for d, hs in zip(docs, hosts)]
    draws = pm.draw_plants(sizes, seed)
    hits, chances, n = [], [], []
    for d, hs, dr in zip(docs, hosts, draws):
        mean = np.concatenate(d).mean(axis=0)
        cen = [p - mean for p in d]
        h_doc = c_doc = 0.0
        for h, (s, qd) in zip(hs, dr):
            alt, q = pm.plant(cen, h, s, qd)
            r = pm.score_vec(alt, q)
            h_doc += r['hit']
            c_doc += r['chance']
        hits.append(h_doc)
        chances.append(c_doc)
        n.append(len(hs))
    return np.array(hits), np.array(chances), np.array(n)


class TestPlanted(unittest.TestCase):
    def test_hosts_exclude_first_and_last(self):
        self.assertEqual(pm.hosts(5), [1, 2, 3])
        self.assertEqual(pm.hosts(2), [])

    def test_distinct_topic_is_found(self):
        rng = np.random.default_rng(1)
        docs = []
        for _ in range(20):
            topics = rng.standard_normal((6, 32)) * 3
            docs.append(_doc(rng, 6, 4, topics))
        hits, chances, n = _score_docs(docs)
        rate = hits.sum() / n.sum()
        self.assertGreater(rate, 0.9)
        lo, hi = pm.boot_metric(hits, chances, n, draws=500)[1]
        self.assertGreater(lo, 0.3)

    def test_one_topic_is_near_chance(self):
        rng = np.random.default_rng(2)
        docs = []
        for _ in range(40):
            topic = rng.standard_normal(32)
            docs.append(_doc(rng, 6, 4, [topic] * 6, noise=1.0))
        hits, chances, n = _score_docs(docs)
        point, (lo, hi) = pm.boot_metric(hits, chances, n, draws=1000)
        self.assertLess(abs(point), 0.12)
        self.assertLessEqual(lo, 0)
        self.assertGreaterEqual(hi, 0)

    def test_plant_changes_only_home_and_destination(self):
        rng = np.random.default_rng(3)
        paras = [rng.standard_normal((k, 8)) for k in (3, 4, 5, 3, 4)]
        alt, q = pm.plant(paras, 2, 1, 1)
        self.assertEqual(q, 3)
        for j in (0, 1, 4):
            self.assertIs(alt[j], paras[j])
        np.testing.assert_array_equal(alt[2], np.delete(paras[2], 1, axis=0))
        np.testing.assert_array_equal(alt[3][:-1], paras[3])
        np.testing.assert_array_equal(alt[3][-1], paras[2][1])
        self.assertEqual(len(paras[2]), 5)  # input untouched
        toks = [[['a'], ['b'], ['c']], [['d'], ['e'], ['f'], ['g']], [['h'], ['i'], ['j']]]
        alt, q = pm.plant(toks, 1, 0, 0)
        self.assertEqual(q, 0)
        self.assertEqual(alt[0], [['a'], ['b'], ['c'], ['d']])
        self.assertEqual(alt[1], [['e'], ['f'], ['g']])
        self.assertIs(alt[2], toks[2])

    def test_draw_is_reproducible_and_ordered(self):
        sizes = [[3, 4, 5], [], [6, 3]]
        a, b = pm.draw_plants(sizes, 20261208), pm.draw_plants(sizes, 20261208)
        self.assertEqual(a, b)
        rng = np.random.default_rng(20261208)
        want = []
        for doc in sizes:
            want.append([(int(rng.integers(m)), int(rng.integers(0, 2))) for m in doc])
        self.assertEqual(a, want)
        self.assertNotEqual(a, pm.draw_plants(sizes, 1))

    def test_resample_moves_whole_documents(self):
        idx = pm.resample_index(7, 50, pm.SEED)
        self.assertEqual(idx.shape, (50, 7))
        self.assertTrue(((idx >= 0) & (idx < 7)).all())
        # a document's plants travel together: per-document sums in, the figure recomputed per resample
        hits, chances, n = np.array([2., 0, 1]), np.array([1., .5, .5]), np.array([3, 1, 2])
        point, ci = pm.boot_metric(hits, chances, n, draws=200)
        self.assertAlmostEqual(point, (3 - 2) / 6)
        idx = pm.resample_index(3, 200, pm.SEED)
        figs = (hits[idx].sum(1) - chances[idx].sum(1)) / n[idx].sum(1)
        self.assertAlmostEqual(ci[0], float(np.percentile(figs, 2.5)))
        # the resampler is separate from the plant generator
        self.assertNotEqual(pm.RESAMPLE_SEED_STREAM, 'plants')

    def test_ties_are_misses_and_counted(self):
        v = np.ones((1, 4))
        alt = [v.repeat(3, 0), v.repeat(3, 0), v.repeat(4, 0)]
        r = pm.score_vec(alt, 2)
        self.assertFalse(r['hit'])
        self.assertTrue(r['tie'])
        self.assertAlmostEqual(r['chance'], 0.25)

    def test_tfidf_arm_finds_lexical_plant(self):
        idf = {t: 1.0 for t in 'abcdxyz'}
        alt = [[['a', 'b'], ['a', 'b'], ['a']], [['c', 'd'], ['c'], ['d', 'c'], ['a', 'b']], [['x', 'y'], ['y', 'z']]]
        r = pm.score_tfidf(alt, 1, idf)
        self.assertTrue(r['hit'])
        self.assertEqual(r['best_other'], 0)

    def test_place_in_home(self):
        self.assertEqual([pm.place(i, 4) for i in range(4)], ['first', 'interior', 'interior', 'last'])

    def test_reading_kills(self):
        self.assertEqual(pm.reading((0.2, (0.15, 0.25)), (0.03, (0.01, 0.05))), 'planted misplacements found')
        self.assertEqual(pm.reading((0.08, (0.05, 0.11)), (0.03, (0.01, 0.05))), 'not found')
        self.assertEqual(pm.reading((0.2, (-0.01, 0.4)), (0.03, (0.01, 0.05))), 'not found')
        self.assertEqual(pm.reading((0.2, (0.15, 0.25)), (0.01, (-0.01, 0.03))), 'not found')
        self.assertEqual(pm.reading((0.2, (0.15, 0.25)), (-0.03, (-0.05, -0.01))), 'not found')


if __name__ == '__main__':
    unittest.main()
